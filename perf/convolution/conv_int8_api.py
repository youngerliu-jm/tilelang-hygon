# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT
"""Cached PyTorch interface for fused HCU INT8 WASP convolution."""

from functools import lru_cache

import torch

from perf.convolution.conv_int8 import _int8_geometry, conv_int8_bias_relu, conv_int8_stem_mmac_bias_relu
from perf.convolution.conv_wasp_api import _resolve_hcu_device


def auto_select_int8_schedule(
    pixels: int,
    ic: int,
    oc: int,
    num_cus: int,
    *,
    use_matrix_load_filter: bool = True,
    kernel_size: int = 3,
    dilation: int = 1,
) -> dict:
    """Select 128 KiB full-LDS tile/K/stage/swizzle schedule for INT8 WASP."""
    oc_rem = oc % 256
    if 0 < oc_rem <= 128:
        tiles_256x128 = ((pixels + 255) // 256) * ((oc + 127) // 128)
        if tiles_256x128 < num_cus and ic % 256 == 0 and (not use_matrix_load_filter or oc % 128 == 0):
            block_m, block_n, block_k, num_stages = 128, 128, 256, 2
        else:
            block_m, block_n = 256, 128
            if ic < 64:
                block_k, num_stages = 64, 2
            elif ic % 128 == 0:
                block_k, num_stages = 128, 2
            elif ic % 64 == 0:
                block_k, num_stages = 64, 4
            else:
                block_k, num_stages = 128, 2
    else:
        tiles_256 = ((pixels + 255) // 256) * ((oc + 255) // 256)
        if (num_cus // 4) < tiles_256 < num_cus and ic % 256 == 0 and (not use_matrix_load_filter or oc % 128 == 0):
            # Small-medium batch: Route A (128x128 BK=256, 128 KiB LDS) fills CUs.
            block_m, block_n, block_k, num_stages = 128, 128, 256, 2
        else:
            block_m, block_n = 256, 256
            if ic < 64:
                # Narrow stem (IC < 64): BK=64 halves K-padding waste (1.44x on Qwen3-Omni conv2d1).
                block_k, num_stages = 64, 2
            elif tiles_256 <= num_cus // 4 and ic % 64 == 0:
                # Tiny batch (LO-only): 128x128 BK=64 4-stage delivered 2.08x speedup on sbx2.
                block_k, num_stages = 64, 4
            elif ic % 128 == 0:
                # Large batch: 256x256 BK=128 2-stage + HyTiS beat BK=64 4-stage on all 4 sbx2 cases (69.75%-73.60% eff peak).
                block_k, num_stages = 128, 2
            elif ic % 64 == 0:
                block_k, num_stages = 64, 4
            else:
                block_k, num_stages = 128, 2

    m_blocks = (pixels + block_m - 1) // block_m
    n_blocks = (oc + block_n - 1) // block_n
    total_blocks = m_blocks * n_blocks
    die_swizzle = num_cus >= 96 and n_blocks > 1 and total_blocks >= num_cus and (num_cus % (2 * n_blocks) == 0)
    kernel_variant = "stem_mmac" if (ic == 1 and kernel_size == 3 and dilation == 1 and oc <= 512) else "wasp"
    return dict(
        block_M=block_m,
        block_N=block_n,
        block_K=block_k,
        num_stages=num_stages,
        use_hytis=True,
        group_oc_tiles_on_die=die_swizzle,
        kernel_variant=kernel_variant,
    )


@lru_cache(maxsize=128)
def _cached_kernel(device_index, shape, **options):
    with torch.cuda.device(device_index):
        return conv_int8_bias_relu(*shape, **options)


@lru_cache(maxsize=128)
def _cached_stem_mmac_kernel(device_index, shape, **options):
    with torch.cuda.device(device_index):
        return conv_int8_stem_mmac_bias_relu(*shape, **options)


def get_conv_int8_kernel(
    N: int,
    H: int,
    W: int,
    IC: int,
    OC: int,
    *,
    kernel_size: int = 3,
    stride: int = 1,
    dilation: int = 1,
    padding: int | None = None,
    block_M: int = 256,
    block_N: int = 256,
    block_K: int = 128,
    num_stages: int = 2,
    num_persistent_blocks: int | None = None,
    use_matrix_load_filter: bool = True,
    k_stagger_groups: int = 0,
    requantize: bool = False,
    use_dsl_matrix_store: bool = False,
    group_oc_tiles_on_die: bool = False,
    use_hytis: bool = False,
    auto_schedule: bool = False,
    kernel_variant: str | None = None,
    waves_per_m: int = 4,
    device: torch.device | str | int | None = None,
):
    """Return a compiled kernel specialized to the static NHWC shape and device.

    The raw output has shape [N*OH*OW, OC]. It accepts a length-one FP32
    activation scale and length-OC FP32 weight scale and bias. With
    requantize=True it takes a length-one FP32 inverse output scale
    after bias and writes INT8. use_dsl_matrix_store selects
    the T.matrix_store epilogue for INT8 output. The grid
    defaults to one persistent CTA per device CU, capped by the output
    tile count. The cache retains kernels and scalar configuration only.
    Use group_oc_tiles_on_die for a two-die launch that alternates raw CTA IDs.
    It applies with multiple OC tiles when the grid is divisible by twice
    the number of OC tiles.
    """
    padding, oh, ow = _int8_geometry(N, H, W, IC, OC, kernel_size, stride, dilation, padding)
    device_index, props, _ = _resolve_hcu_device(device)
    if num_persistent_blocks is None:
        num_persistent_blocks = props.multi_processor_count
    if auto_schedule:
        auto_cfg = auto_select_int8_schedule(
            N * oh * ow,
            IC,
            OC,
            num_persistent_blocks,
            use_matrix_load_filter=use_matrix_load_filter,
            kernel_size=kernel_size,
            dilation=dilation,
        )
        block_M = auto_cfg["block_M"]
        block_N = auto_cfg["block_N"]
        block_K = auto_cfg["block_K"]
        num_stages = auto_cfg["num_stages"]
        use_hytis = True
        group_oc_tiles_on_die = group_oc_tiles_on_die or auto_cfg["group_oc_tiles_on_die"]
        if kernel_variant is None:
            kernel_variant = auto_cfg["kernel_variant"]
    resolved_variant = "wasp" if kernel_variant is None else kernel_variant
    if resolved_variant == "stem_mmac":
        return _cached_stem_mmac_kernel(
            device_index,
            (N, H, W, IC, OC),
            kernel_size=kernel_size,
            stride=stride,
            dilation=dilation,
            padding=padding,
            num_persistent_blocks=num_persistent_blocks,
            requantize=requantize,
            waves_per_m=waves_per_m,
        )
    if resolved_variant != "wasp":
        raise ValueError(f"unsupported INT8 kernel_variant: {resolved_variant!r}")
    return _cached_kernel(
        device_index,
        (N, H, W, IC, OC),
        kernel_size=kernel_size,
        stride=stride,
        dilation=dilation,
        padding=padding,
        block_M=block_M,
        block_N=block_N,
        block_K=block_K,
        num_stages=num_stages,
        num_persistent_blocks=num_persistent_blocks,
        use_matrix_load_filter=use_matrix_load_filter,
        k_stagger_groups=k_stagger_groups,
        requantize=requantize,
        use_dsl_matrix_store=use_dsl_matrix_store,
        group_oc_tiles_on_die=group_oc_tiles_on_die,
        use_hytis=use_hytis,
    )


def conv2d_int8_bias_relu(
    input: torch.Tensor,
    weight: torch.Tensor,
    activation_scale: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor,
    *,
    output_inv_scale: torch.Tensor | None = None,
    stride: int = 1,
    dilation: int = 1,
    padding: int | None = None,
    **kernel_options,
) -> torch.Tensor:
    """Run INT8 NHWC convolution, dequantization, bias and ReLU.

    The input and weight use symmetric INT8 quantization with zero point zero
    and layouts NHWC and OC/KH/KW/IC. The FP32 activation scale is per tensor.
    The FP32 weight scale and bias are per output channel. All tensors must
    be contiguous on the same HCU device. This is a forward inference API.
    The output defaults to FP16. Pass a scalar or length-one FP32
    output_inv_scale (positive and finite) for symmetric per-tensor INT8.
    The result is multiplied by this inverse scale, rounded to nearest even,
    and saturated to [0, 127] after ReLU.
    """
    tensors = (
        ("input", input, torch.int8),
        ("weight", weight, torch.int8),
        ("activation_scale", activation_scale, torch.float32),
        ("weight_scale", weight_scale, torch.float32),
        ("bias", bias, torch.float32),
    )
    if output_inv_scale is not None:
        tensors += (("output_inv_scale", output_inv_scale, torch.float32),)
    for name, tensor, dtype in tensors:
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")
        if tensor.dtype != dtype or not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous with dtype {dtype}")
        if input.device.type != "cuda" or tensor.device != input.device:
            raise ValueError("all tensors must be on the same CUDA/HIP device")
    if input.ndim != 4 or weight.ndim != 4:
        raise ValueError("input and weight must be NHWC and OC/KH/KW/IC tensors")
    n, h, w, ic = input.shape
    oc, kh, kw, weight_ic = weight.shape
    if ic != weight_ic:
        raise ValueError("input and weight channel counts must match")
    if kh != kw:
        raise ValueError("INT8 WASP convolution requires a square filter")
    if activation_scale.shape not in ((), (1,)):
        raise ValueError("activation_scale must be a scalar or a length-one tensor")
    if output_inv_scale is not None and output_inv_scale.shape not in ((), (1,)):
        raise ValueError("output_inv_scale must be a scalar or a length-one tensor")
    if weight_scale.shape != (oc,) or bias.shape != (oc,):
        raise ValueError("weight_scale and bias must be length-OC tensors")
    padding, oh, ow = _int8_geometry(n, h, w, ic, oc, kh, stride, dilation, padding)
    kernel = get_conv_int8_kernel(
        n,
        h,
        w,
        ic,
        oc,
        kernel_size=kh,
        stride=stride,
        dilation=dilation,
        padding=padding,
        requantize=output_inv_scale is not None,
        device=input.device,
        **kernel_options,
    )
    with torch.cuda.device(input.device):
        args = (input, weight, activation_scale.reshape(1), weight_scale, bias)
        if output_inv_scale is not None:
            args += (output_inv_scale.reshape(1),)
        return kernel(*args).view(n, oh, ow, oc)
