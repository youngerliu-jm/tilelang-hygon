# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT
"""CPU contract tests for INT8 WASP HyTiS tail planner and schedule selector."""

import pytest

from perf.convolution.conv_int8 import (
    _int8_geometry,
    _map_tile_id_py,
    _plan_int8_hytis_tail,
    _select_adaptive_tile_layout,
    conv_int8_bias_relu,
    conv_int8_stem_mmac_bias_relu,
)
from perf.convolution.conv_int8_api import auto_select_int8_schedule


def test_plan_int8_hytis_tail_two_level():
    # Case 1/2/3/4 on 96 CU: 392 tiles = 4 waves of 96 + 8 tail tiles -> 64x 64x128 L2 tiles (factor=8).
    plan = _plan_int8_hytis_tail(392, 96, 256, 256, True, 2)
    assert plan is not None
    assert plan["n1_waves"] == 4
    assert plan["n1_tiles"] == 384
    assert plan["rem_tiles"] == 8
    assert plan["l2_block_m"] == 64
    assert plan["l2_half_m"] == 32
    assert plan["l2_block_n"] == 128
    assert plan["factor"] == 8
    assert plan["n2_tiles"] == 64
    assert plan["lo_only"] is False

    # Fallback to 128x128 (factor=4) when 64x128 exceeds 1 wave (e.g. rem=16 -> 16*8=128>96, 16*4=64<=96)
    # or when allow_m64=False (use_dsl_matrix_store).
    plan_fb = _plan_int8_hytis_tail(96 + 16, 96, 256, 256, True, 2)
    assert plan_fb is not None and plan_fb["l2_block_m"] == 128 and plan_fb["factor"] == 4
    plan_dsl = _plan_int8_hytis_tail(392, 96, 256, 256, True, 2, allow_m64=False)
    assert plan_dsl is not None and plan_dsl["l2_block_m"] == 128 and plan_dsl["factor"] == 4


def test_plan_int8_hytis_tail_lo_only():
    # Tiny batch: 8 tiles on 96 CU -> LO-only 64x 64x128 tiles.
    plan = _plan_int8_hytis_tail(8, 96, 256, 256, True, 4)
    assert plan is not None
    assert plan["lo_only"] is True
    assert plan["n1_waves"] == 0
    assert plan["l2_block_m"] == 64
    assert plan["n2_tiles"] == 64


def test_plan_int8_hytis_tail_inactive():
    # Exact multiple of CUs -> no tail.
    assert _plan_int8_hytis_tail(384, 96, 256, 256, True, 2) is None
    # Disabled.
    assert _plan_int8_hytis_tail(392, 96, 256, 256, False, 2) is None
    # Tail too large to fit in 1 wave at factor=4 (25 * 4 = 100 > 96).
    assert _plan_int8_hytis_tail(96 + 25, 96, 256, 256, True, 2) is None
    # Already 128x128 -> no finer hardware-aligned Level 2.
    assert _plan_int8_hytis_tail(10, 8, 128, 128, True, 2) is None


def test_adaptive_tile_layout_bijection():
    m_tiles, n_tiles = 12, 16
    kind, gs = _select_adaptive_tile_layout(m_tiles, n_tiles, 48, 256, 256, m_tiles * n_tiles)
    seen = {_map_tile_id_py(tid, m_tiles, n_tiles, kind, gs) for tid in range(m_tiles * n_tiles)}
    assert len(seen) == m_tiles * n_tiles


def test_auto_select_int8_schedule():
    # Large batch Case 2 (1x1, 50176 pixels, IC=2048, OC=512, 96 CU)
    cfg_c2 = auto_select_int8_schedule(1024 * 7 * 7, 2048, 512, 96)
    assert cfg_c2["block_M"] == 256 and cfg_c2["block_N"] == 256
    assert cfg_c2["block_K"] == 128 and cfg_c2["num_stages"] == 2
    assert cfg_c2["use_hytis"] is True
    assert cfg_c2["group_oc_tiles_on_die"] is True

    # Large batch Case 4 (3x3, 100352 pixels, IC=256, OC=256, 96 CU)
    cfg_c4 = auto_select_int8_schedule(512 * 14 * 14, 256, 256, 96)
    assert cfg_c4["block_M"] == 256 and cfg_c4["block_N"] == 256
    assert cfg_c4["block_K"] == 128 and cfg_c4["num_stages"] == 2
    assert cfg_c4["use_hytis"] is True
    assert cfg_c4["group_oc_tiles_on_die"] is False

    # Small-medium batch (N=128 on Case 2 -> 50 tiles on 96 CU -> Route A 128x128 BK=256 2s)
    cfg_med = auto_select_int8_schedule(128 * 7 * 7, 2048, 512, 96)
    assert cfg_med["block_M"] == 128 and cfg_med["block_N"] == 128
    assert cfg_med["block_K"] == 256 and cfg_med["num_stages"] == 2
    assert cfg_med["use_hytis"] is True

    # Tiny batch (N=16 on Case 2 -> 8 tiles <= 24 -> 256x256 BK=64 4s LO-only)
    cfg_tiny = auto_select_int8_schedule(16 * 7 * 7, 2048, 512, 96)
    assert cfg_tiny["block_M"] == 256 and cfg_tiny["block_N"] == 256
    assert cfg_tiny["block_K"] == 64 and cfg_tiny["num_stages"] == 4
    assert cfg_tiny["use_hytis"] is True
    assert cfg_tiny["group_oc_tiles_on_die"] is False


def test_auto_select_int8_schedule_extended_branches():
    # OC % 256 != 0 and OC % 128 == 0: large batch -> 256x128 BK=128 2s + die swizzle (96 % 6 == 0).
    cfg_oc384 = auto_select_int8_schedule(256 * 7 * 7, 512, 384, 96)
    assert (cfg_oc384["block_M"], cfg_oc384["block_N"]) == (256, 128)
    assert (cfg_oc384["block_K"], cfg_oc384["num_stages"]) == (128, 2)
    assert cfg_oc384["use_hytis"] is True
    assert cfg_oc384["group_oc_tiles_on_die"] is True

    # OC=128 with IC=192 (not divisible by 128) -> 256x128 BK=64 4s, single OC tile -> no die swizzle.
    cfg_oc128_ic192 = auto_select_int8_schedule(256 * 7 * 7, 192, 128, 96)
    assert (cfg_oc128_ic192["block_M"], cfg_oc128_ic192["block_N"]) == (256, 128)
    assert (cfg_oc128_ic192["block_K"], cfg_oc128_ic192["num_stages"]) == (64, 4)
    assert cfg_oc128_ic192["group_oc_tiles_on_die"] is False

    # OC=384 with small tile count (< num_cus) and IC % 256 == 0 -> Route A 128x128 BK=256 2s.
    cfg_oc384_small = auto_select_int8_schedule(16 * 7 * 7, 512, 384, 96)
    assert (cfg_oc384_small["block_M"], cfg_oc384_small["block_N"]) == (128, 128)
    assert (cfg_oc384_small["block_K"], cfg_oc384_small["num_stages"]) == (256, 2)
    assert cfg_oc384_small["group_oc_tiles_on_die"] is False

    # Large batch with IC % 128 != 0 and IC % 64 == 0 -> 256x256 BK=64 4s.
    cfg_ic192 = auto_select_int8_schedule(512 * 14 * 14, 192, 256, 96)
    assert (cfg_ic192["block_M"], cfg_ic192["block_N"]) == (256, 256)
    assert (cfg_ic192["block_K"], cfg_ic192["num_stages"]) == (64, 4)

    # Large batch with non-64-aligned IC -> 256x256 BK=128 2s (falls back to TLS weights in kernel).
    cfg_ic96 = auto_select_int8_schedule(512 * 14 * 14, 96, 256, 96)
    assert (cfg_ic96["block_M"], cfg_ic96["block_N"]) == (256, 256)
    assert (cfg_ic96["block_K"], cfg_ic96["num_stages"]) == (128, 2)

    # Route A guard on OC % 128 != 0 when use_matrix_load_filter=True vs False.
    # OC=400 (400 % 256 = 144 > 128) stays 256x256 when MLS guard blocks Route A.
    cfg_mls_guard = auto_select_int8_schedule(128 * 7 * 7, 512, 400, 96, use_matrix_load_filter=True)
    assert (cfg_mls_guard["block_M"], cfg_mls_guard["block_N"]) == (256, 256)
    cfg_tls_route_a = auto_select_int8_schedule(128 * 7 * 7, 512, 400, 96, use_matrix_load_filter=False)
    assert (cfg_tls_route_a["block_M"], cfg_tls_route_a["block_N"]) == (128, 128)
    assert (cfg_tls_route_a["block_K"], cfg_tls_route_a["num_stages"]) == (256, 2)

    # P1-C: 0 < OC % 256 <= 128 (e.g. SDXL OC=320, OC=272) selects 256x128 to reduce N padding waste.
    cfg_sdxl320 = auto_select_int8_schedule(2 * 128 * 128, 320, 320, 96)
    assert (cfg_sdxl320["block_M"], cfg_sdxl320["block_N"]) == (256, 128)
    assert (cfg_sdxl320["block_K"], cfg_sdxl320["num_stages"]) == (64, 4)
    cfg_oc272 = auto_select_int8_schedule(128 * 7 * 7, 512, 272, 96, use_matrix_load_filter=True)
    assert (cfg_oc272["block_M"], cfg_oc272["block_N"]) == (256, 128)
    assert (cfg_oc272["block_K"], cfg_oc272["num_stages"]) == (128, 2)

    # P1-A / P3-MMAC: narrow stem IC=1 3x3 dilation=1 OC<=512 routes to stem_mmac;
    # other narrow stems (e.g. RGB IC=3, dilation>1, 1x1, OC>512) stay on WASP BK=64 2s.
    cfg_conv2d1 = auto_select_int8_schedule(16 * 64 * 50, 1, 480, 96)
    assert (cfg_conv2d1["block_M"], cfg_conv2d1["block_N"]) == (256, 256)
    assert (cfg_conv2d1["block_K"], cfg_conv2d1["num_stages"]) == (64, 2)
    assert cfg_conv2d1["kernel_variant"] == "stem_mmac"
    cfg_rgb = auto_select_int8_schedule(16 * 64 * 64, 3, 64, 96)
    assert (cfg_rgb["block_M"], cfg_rgb["block_N"]) == (256, 128)
    assert (cfg_rgb["block_K"], cfg_rgb["num_stages"]) == (64, 2)
    assert cfg_rgb["kernel_variant"] == "wasp"
    assert auto_select_int8_schedule(16 * 64 * 50, 1, 480, 96, kernel_size=1)["kernel_variant"] == "wasp"
    assert auto_select_int8_schedule(16 * 64 * 50, 1, 480, 96, dilation=2)["kernel_variant"] == "wasp"
    assert auto_select_int8_schedule(16 * 64 * 50, 1, 640, 96)["kernel_variant"] == "wasp"

    # Non-aligned medium/large IC (e.g. Qwen3-Omni conv2d2 IC=480 -> OC=480) keeps BK=128 2s.
    cfg_conv2d2 = auto_select_int8_schedule(32 * 32 * 25, 480, 480, 96)
    assert (cfg_conv2d2["block_M"], cfg_conv2d2["block_N"]) == (256, 256)
    assert (cfg_conv2d2["block_K"], cfg_conv2d2["num_stages"]) == (128, 2)

    # die_swizzle across num_cus in {48, 96, 192} and wide OC=1536 / 4096.
    assert auto_select_int8_schedule(96 * 128, 512, 1536, 48)["group_oc_tiles_on_die"] is False
    assert auto_select_int8_schedule(96 * 128, 512, 1536, 96)["group_oc_tiles_on_die"] is True
    assert auto_select_int8_schedule(96 * 128, 512, 1536, 192)["group_oc_tiles_on_die"] is True
    assert auto_select_int8_schedule(64 * 14 * 14, 256, 4096, 96)["group_oc_tiles_on_die"] is True
    assert auto_select_int8_schedule(64 * 14 * 14, 256, 4096, 192)["group_oc_tiles_on_die"] is True
    assert auto_select_int8_schedule(64 * 14 * 14, 256, 1280, 96)["group_oc_tiles_on_die"] is False


@pytest.mark.parametrize(
    "rem,block_n,allow_m64,expected",
    [
        (0, 256, True, None),
        (8, 256, True, (64, 128, 8, 64)),
        (12, 256, True, (64, 128, 8, 96)),
        (13, 256, True, (128, 128, 4, 52)),
        (16, 256, True, (128, 128, 4, 64)),
        (24, 256, True, (128, 128, 4, 96)),
        (25, 256, True, None),
        (12, 256, False, (128, 128, 4, 48)),
        (12, 128, True, (64, 128, 4, 48)),
        (24, 128, True, (64, 128, 4, 96)),
        (25, 128, True, (128, 128, 2, 50)),
        (48, 128, True, (128, 128, 2, 96)),
        (49, 128, True, None),
        (12, 128, False, (128, 128, 2, 24)),
    ],
)
def test_plan_int8_hytis_tail_boundaries(rem, block_n, allow_m64, expected):
    plan = _plan_int8_hytis_tail(96 + rem, 96, 256, block_n, True, 2, allow_m64=allow_m64)
    if expected is None:
        assert plan is None
    else:
        l2_m, l2_n, factor, n2_tiles = expected
        assert plan is not None
        assert (plan["l2_block_m"], plan["l2_block_n"], plan["factor"], plan["n2_tiles"]) == (
            l2_m,
            l2_n,
            factor,
            n2_tiles,
        )
        assert plan["l2_half_m"] == l2_m // 2
        assert plan["lo_only"] is False


def test_conv_int8_parameter_guards():
    with pytest.raises(ValueError, match="1x1 filter"):
        conv_int8_bias_relu(1, 8, 8, 128, 128, kernel_size=3, k_stagger_groups=2)
    with pytest.raises(ValueError, match="power of two"):
        conv_int8_bias_relu(1, 8, 8, 128, 128, kernel_size=1, k_stagger_groups=3)
    with pytest.raises(ValueError, match="128 KiB"):
        conv_int8_bias_relu(1, 8, 8, 256, 256, block_M=256, block_N=256, block_K=256, num_stages=2)
    with pytest.raises(ValueError, match="128 KiB"):
        conv_int8_bias_relu(1, 8, 8, 128, 256, block_M=256, block_N=256, block_K=128, num_stages=4)
    with pytest.raises(ValueError, match="INT8 output"):
        conv_int8_bias_relu(1, 8, 8, 128, 256, requantize=False, use_dsl_matrix_store=True)
    with pytest.raises(ValueError, match="block_M=128/256"):
        conv_int8_bias_relu(1, 8, 8, 128, 256, block_M=64)
    with pytest.raises(ValueError, match="num_stages"):
        conv_int8_bias_relu(1, 8, 8, 128, 256, num_stages=3)
    with pytest.raises(ValueError, match="static integers"):
        _int8_geometry(0, 8, 8, 64, 64, 3, 1, 1, None)
    with pytest.raises(ValueError, match="overflow"):
        _int8_geometry(1, 8, 8, 20000, 64, 3, 1, 1, None)


def test_conv_int8_stem_mmac_parameter_guards():
    with pytest.raises(ValueError, match="IC=1, kernel_size=3, and dilation=1"):
        conv_int8_stem_mmac_bias_relu(1, 16, 16, 3, 64, kernel_size=3, dilation=1)
    with pytest.raises(ValueError, match="IC=1, kernel_size=3, and dilation=1"):
        conv_int8_stem_mmac_bias_relu(1, 16, 16, 1, 64, kernel_size=1, dilation=1)
    with pytest.raises(ValueError, match="IC=1, kernel_size=3, and dilation=1"):
        conv_int8_stem_mmac_bias_relu(1, 16, 16, 1, 64, kernel_size=3, dilation=2)
    with pytest.raises(ValueError, match="waves_per_m"):
        conv_int8_stem_mmac_bias_relu(1, 16, 16, 1, 64, waves_per_m=3)
    with pytest.raises(ValueError, match="num_persistent_blocks"):
        conv_int8_stem_mmac_bias_relu(1, 16, 16, 1, 64, num_persistent_blocks=0)
