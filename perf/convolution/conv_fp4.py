"""gfx946 implicit convolution for prepacked FP4, INT4 and UINT4 tensors."""

import math

import tilelang as tl
import tilelang.hcu.language as T

from perf.convolution.conv_wasp import _conv_geometry


_MANUAL_ASYNC = {"no_implicit_async_commit_wait": 1}

_FP4_STORE_SOURCE = r"""
#include <tl_templates/hcu/core.hpp>
namespace conv_fp4_epi {

struct alignas(16) u32x4 {
  unsigned int x, y, z, w;
};

struct alignas(8) u32x2 {
  unsigned int x, y;
};

TL_DEVICE unsigned int perm_u32(unsigned int hi, unsigned int lo, unsigned int sel) {
  return __builtin_amdgcn_perm(hi, lo, sel);
}

TL_DEVICE ::tl::index_t scoped_k_base(::tl::index_t value) {
  asm volatile("" : "+s"(value));
  return value;
}

TL_DEVICE unsigned int bperm_lane(int src_lane, unsigned int val) {
  return static_cast<unsigned int>(__builtin_amdgcn_ds_bpermute(src_lane << 2, static_cast<int>(val)));
}

template <int WaveM, int WaveN, int WaveRows = 2>
TL_DEVICE void store_fp4_tile(
    const float* __restrict__ accum,
    void* __restrict__ dst_raw,
    int oc_bytes,
    int m_base,
    int n_base,
    int wave_base,
    int scale_e8m0) {
  static_assert(WaveM % 16 == 0 && (WaveN == 64 || WaveN == 128), "WaveN must be 64 or 128");
  signed char* __restrict__ dst_bytes = reinterpret_cast<signed char*>(dst_raw);
  constexpr int MT = WaveM / 16;
  constexpr int NT = WaveN / 16;
  constexpr int MT_STRIDE = NT * 4;
  const int wave = ::tl::get_warp_id() - wave_base;
  const int wm = wave % WaveRows;
  const int wn = wave / WaveRows;
  const int lane = ::tl::get_lane_id();
  const int row_in_16 = lane & 15;
  const int col_grp = lane >> 4;  // 0..3
  const int peer1 = lane ^ 16;
  const int peer2 = lane ^ 32;
  const int n_byte_base = (n_base + wn * WaveN) >> 1;

  #pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    unsigned int p[4];
    if constexpr (WaveN == 128) {
      #pragma unroll
      for (int k = 0; k < 4; ++k) {
        int idx0 = mt * MT_STRIDE + (2 * k) * 4;
        int idx1 = mt * MT_STRIDE + (2 * k + 1) * 4;
        unsigned int b0 = static_cast<unsigned int>(__builtin_hcu_cvt_scale_pk_fp4_f32(accum[idx0 + 0], accum[idx0 + 1], scale_e8m0, 0, 4, 0));
        unsigned int b1 = static_cast<unsigned int>(__builtin_hcu_cvt_scale_pk_fp4_f32(accum[idx0 + 2], accum[idx0 + 3], scale_e8m0, 0, 4, 0));
        unsigned int b2 = static_cast<unsigned int>(__builtin_hcu_cvt_scale_pk_fp4_f32(accum[idx1 + 0], accum[idx1 + 1], scale_e8m0, 0, 4, 0));
        unsigned int b3 = static_cast<unsigned int>(__builtin_hcu_cvt_scale_pk_fp4_f32(accum[idx1 + 2], accum[idx1 + 3], scale_e8m0, 0, 4, 0));
        unsigned int lo16 = perm_u32(b1, b0, 0x0c0c0400u);
        unsigned int hi16 = perm_u32(b3, b2, 0x0c0c0400u);
        p[k] = perm_u32(hi16, lo16, 0x05040100u);
      }
    } else {
      #pragma unroll
      for (int k = 0; k < 4; ++k) {
        int idx = mt * MT_STRIDE + k * 4;
        unsigned int b0 = static_cast<unsigned int>(__builtin_hcu_cvt_scale_pk_fp4_f32(accum[idx + 0], accum[idx + 1], scale_e8m0, 0, 4, 0));
        unsigned int b1 = static_cast<unsigned int>(__builtin_hcu_cvt_scale_pk_fp4_f32(accum[idx + 2], accum[idx + 3], scale_e8m0, 0, 4, 0));
        p[k] = perm_u32(b1, b0, 0x0c0c0400u);
      }
    }

    // 4x4 register transpose across col_grp (0..3)
    const bool odd1 = (col_grp & 1) != 0;
    unsigned int s0 = odd1 ? p[0] : p[1];
    unsigned int s2 = odd1 ? p[2] : p[3];
    unsigned int r0 = bperm_lane(peer1, s0);
    unsigned int r2 = bperm_lane(peer1, s2);
    unsigned int a0 = odd1 ? r0 : p[0];
    unsigned int a1 = odd1 ? p[1] : r0;
    unsigned int a2 = odd1 ? r2 : p[2];
    unsigned int a3 = odd1 ? p[3] : r2;

    const bool hi2 = (col_grp & 2) != 0;
    unsigned int t0 = hi2 ? a0 : a2;
    unsigned int t1 = hi2 ? a1 : a3;
    unsigned int b0 = bperm_lane(peer2, t0);
    unsigned int b1 = bperm_lane(peer2, t1);
    unsigned int w0 = hi2 ? b0 : a0;
    unsigned int w1 = hi2 ? b1 : a1;
    unsigned int w2 = hi2 ? a2 : b0;
    unsigned int w3 = hi2 ? a3 : b1;

    const int m = m_base + wm * WaveM + mt * 16 + row_in_16;
    if constexpr (WaveN == 128) {
      u32x4 out;
      out.x = perm_u32(w1, w0, 0x05040100u);
      out.y = perm_u32(w3, w2, 0x05040100u);
      out.z = perm_u32(w1, w0, 0x07060302u);
      out.w = perm_u32(w3, w2, 0x07060302u);
      u32x4* dst_ptr = reinterpret_cast<u32x4*>(dst_bytes + static_cast<long long>(m) * oc_bytes + n_byte_base + col_grp * 16);
      *dst_ptr = out;
    } else {
      u32x2 out;
      out.x = perm_u32(w1, w0, 0x05040100u);
      out.y = perm_u32(w3, w2, 0x05040100u);
      u32x2* dst_ptr = reinterpret_cast<u32x2*>(dst_bytes + static_cast<long long>(m) * oc_bytes + n_byte_base + col_grp * 8);
      *dst_ptr = out;
    }
  }
}

}  // namespace conv_fp4_epi
"""


def _packed4_compute(packed_int4_signed):
    if packed_int4_signed is None:
        return T.float32, None
    return T.int32, {"tl.hcu.packed_int4_signed": int(packed_int4_signed)}


def _conv_fp4_kernel(batch, height, width, ic, oc, kernel_size, stride, dilation, padding, use_matrix_load_filter, packed_int4_signed):
    _, output_h, output_w = _conv_geometry(height, width, kernel_size, kernel_size, stride, dilation, padding)
    pixels = batch * output_h * output_w
    sample_count = kernel_size * kernel_size
    block_m, block_n, block_k = 32, 32, 128
    fp4 = T.float4_e2m1fn
    accum_dtype, gemm_annotations = _packed4_compute(packed_int4_signed)
    filter_shape = (oc, sample_count * ic) if use_matrix_load_filter else (oc, kernel_size, kernel_size, ic)

    @T.prim_func
    def main(
        A: T.Tensor((batch, height, width, ic), fp4),
        B: T.Tensor(filter_shape, fp4),
        O: T.Tensor((pixels, oc), accum_dtype),
    ):
        with T.Kernel(T.ceildiv(oc, block_n), T.ceildiv(pixels, block_m), threads=64) as (tile_n, tile_m):
            a_lds = T.alloc_shared((block_m, block_k), fp4)
            b_lds = T.alloc_shared((block_n, block_k), fp4)
            accum = T.alloc_fragment((block_m, block_n), accum_dtype)
            pixel_start = tile_m * block_m
            channel_start = tile_n * block_n
            T.clear(accum)
            for channel_block in T.serial(T.ceildiv(ic, block_k)):
                for sample_idx in T.unroll(sample_count):
                    T.img2col_load(
                        A,
                        a_lds,
                        output_coord=(pixel_start % output_w, pixel_start // output_w % output_h, pixel_start // (output_h * output_w)),
                        filter_size=kernel_size,
                        stride=stride,
                        dilation=dilation,
                        padding=padding,
                        coffset=channel_block,
                        sample_idx=sample_idx,
                    )
                    if use_matrix_load_filter:
                        filter_k_start = sample_idx * ic + channel_block * block_k
                        T.matrix_load(
                            B[channel_start : channel_start + block_n, filter_k_start : filter_k_start + block_k],
                            b_lds,
                            bypass_l1=True,
                        )
                    else:
                        T.filter_load(B, b_lds, output_channel=channel_start, coffset=channel_block, sample_idx=sample_idx)
                    T.s_waitcnt(0, "vmcnt")
                    T.sync_threads()
                    T.gemm(a_lds, b_lds, accum, transpose_B=True, annotations=gemm_annotations)
                    T.s_waitcnt(0, "lgkmcnt")
                    T.sync_threads()
            T.copy(accum, O[pixel_start : pixel_start + block_m, channel_start : channel_start + block_n])

    return main


def _conv_fp4_wasp_kernel(batch, height, width, ic, oc, kernel_size, stride, dilation, padding, use_matrix_load_filter, packed_int4_signed):
    _, output_h, output_w = _conv_geometry(height, width, kernel_size, kernel_size, stride, dilation, padding)
    pixels = batch * output_h * output_w
    sample_count = kernel_size * kernel_size
    block_m, block_n, block_k = 32, 32, 128
    channel_tiles = (ic + block_k - 1) // block_k
    steps = sample_count * channel_tiles
    fp4 = T.float4_e2m1fn
    accum_dtype, gemm_annotations = _packed4_compute(packed_int4_signed)
    filter_shape = (oc, sample_count * ic) if use_matrix_load_filter else (oc, kernel_size, kernel_size, ic)

    @T.prim_func
    def main(
        A: T.Tensor((batch, height, width, ic), fp4),
        B: T.Tensor(filter_shape, fp4),
        O: T.Tensor((pixels, oc), accum_dtype),
    ):
        with T.Kernel(T.ceildiv(oc, block_n), T.ceildiv(pixels, block_m), threads=128) as (tile_n, tile_m):
            a_lds = T.alloc_shared((2, block_m, block_k), fp4)
            b_lds = T.alloc_shared((2, block_n, block_k), fp4)
            accum = T.alloc_fragment((block_m, block_n), accum_dtype)
            thread = T.get_thread_binding()
            pixel_start = tile_m * block_m
            channel_start = tile_n * block_n
            T.abarrier_init(0, 1)
            T.abarrier_init(1, 1)
            T.abarrier_init(2, 1)
            T.abarrier_init(3, 1)
            T.ebarrier_sync_cnt(0, 2)

            if thread < 64:
                for channel_block in T.serial(channel_tiles):
                    for sample_idx in T.unroll(sample_count):
                        step = channel_block * sample_count + sample_idx
                        slot = step % 2
                        phase = step // 2 % 2
                        T.abarrier_wait(slot, phase)
                        T.abarrier_seq(2 + slot)
                        T.img2col_load(
                            A,
                            a_lds[slot, :, :],
                            output_coord=(pixel_start % output_w, pixel_start // output_w % output_h, pixel_start // (output_h * output_w)),
                            filter_size=kernel_size,
                            stride=stride,
                            dilation=dilation,
                            padding=padding,
                            coffset=channel_block,
                            sample_idx=sample_idx,
                            annotations=_MANUAL_ASYNC,
                        )
                        if use_matrix_load_filter:
                            filter_k_start = sample_idx * ic + channel_block * block_k
                            T.matrix_load(
                                B[channel_start : channel_start + block_n, filter_k_start : filter_k_start + block_k],
                                b_lds[slot, :, :],
                                bypass_l1=True,
                                annotations=_MANUAL_ASYNC,
                            )
                        else:
                            T.filter_load(
                                B,
                                b_lds[slot, :, :],
                                output_channel=channel_start,
                                coffset=channel_block,
                                sample_idx=sample_idx,
                                annotations=_MANUAL_ASYNC,
                            )
                        T.abarrier_arrive(2 + slot)
            else:
                a_frag = T.alloc_fragment((block_m, block_k), fp4)
                b_frag = T.alloc_fragment((block_n, block_k), fp4)
                T.abarrier_arrive(0)
                T.abarrier_arrive(1)
                T.clear(accum)
                for step in T.serial(steps):
                    slot = step % 2
                    phase = step // 2 % 2
                    T.abarrier_wait(2 + slot, phase)
                    T.ds_read_format(a_lds[slot, :, :], a_frag)
                    T.ds_read_format(b_lds[slot, :, :], b_frag)
                    T.abarrier_arrive(slot)
                    T.sched_barrier(0)
                    T.gemm(a_frag, b_frag, accum, transpose_B=True, annotations=gemm_annotations)
                T.copy(accum, O[pixel_start : pixel_start + block_m, channel_start : channel_start + block_n])

    return main


def _map_tile_id_py(tid, m_tiles, n_tiles, layout_kind, group_size):
    if layout_kind == "row":
        return tid // n_tiles, tid % n_tiles
    if layout_kind == "group_m":
        group_tiles = group_size * n_tiles
        gid = tid // group_tiles
        in_g = tid % group_tiles
        first_m = gid * group_size
        cur_gm = min(group_size, m_tiles - first_m)
        return first_m + in_g % cur_gm, in_g // cur_gm
    # group_n
    group_tiles = group_size * m_tiles
    gid = tid // group_tiles
    in_g = tid % group_tiles
    first_n = gid * group_size
    cur_gn = min(group_size, n_tiles - first_n)
    return in_g // cur_gn, first_n + in_g % cur_gn


def _map_tile_id_tir(tid, m_tiles, n_tiles, layout_kind, group_size):
    if layout_kind == "row":
        return tid // n_tiles, tid % n_tiles
    if layout_kind == "group_m":
        group_tiles = group_size * n_tiles
        gid = tid // group_tiles
        in_g = tid % group_tiles
        first_m = gid * group_size
        cur_gm = T.min(group_size, m_tiles - first_m)
        return first_m + in_g % cur_gm, in_g // cur_gm
    group_tiles = group_size * m_tiles
    gid = tid // group_tiles
    in_g = tid % group_tiles
    first_n = gid * group_size
    cur_gn = T.min(group_size, n_tiles - first_n)
    return in_g // cur_gn, first_n + in_g % cur_gn


def _select_adaptive_tile_layout(m_tiles, n_tiles, grid_x, full_m, full_n, active_tiles):
    """HyTiS §3.3 analytical model: minimize wave-level DRAM->L2 traffic."""
    if m_tiles <= 1 or n_tiles <= 1 or active_tiles <= grid_x:
        return "row", 1
    candidates = [("row", 1)]
    s_gm_f = math.sqrt(grid_x * full_n / full_m)
    for s in {max(1, min(m_tiles, math.floor(s_gm_f))), max(1, min(m_tiles, math.ceil(s_gm_f)))}:
        candidates.append(("group_m", s))
    s_gn_f = math.sqrt(grid_x * full_m / full_n)
    for s in {max(1, min(n_tiles, math.floor(s_gn_f))), max(1, min(n_tiles, math.ceil(s_gn_f)))}:
        candidates.append(("group_n", s))

    best = ("row", 1)
    best_vol = None
    for kind, gs in candidates:
        vol = 0
        for wave_start in range(0, active_tiles, grid_x):
            ms, ns = set(), set()
            for tid in range(wave_start, min(wave_start + grid_x, active_tiles)):
                tm, tn = _map_tile_id_py(tid, m_tiles, n_tiles, kind, gs)
                ms.add(tm)
                ns.add(tn)
            vol += len(ms) * full_m + len(ns) * full_n
        if best_vol is None or vol < best_vol:
            best_vol = vol
            best = (kind, gs)
    return best


def _plan_hytis_tail(total_tiles, num_persistent_blocks, block_m, block_n, use_hytis, persistent, use_wdra):
    if not (use_hytis and persistent and use_wdra and block_m in (64, 128) and block_n in (128, 256)):
        return None
    n1_waves, rem_tiles = divmod(total_tiles, num_persistent_blocks)
    if rem_tiles == 0:
        return None
    full_m = 2 * block_m
    # Prefer the finest hardware-aligned Level 2 tile that fits all tail work in one wave.
    # Handles both two-level (n1_waves >= 1) and LO-only (n1_waves == 0, small batch).
    for l2_full_m, l2_n in ((64, 128), (128, 128)):
        if full_m % l2_full_m != 0 or block_n % l2_n != 0:
            continue
        sub_m, sub_n = full_m // l2_full_m, block_n // l2_n
        factor = sub_m * sub_n
        if factor > 1 and rem_tiles * factor <= num_persistent_blocks:
            return dict(
                n1_waves=n1_waves,
                n1_tiles=n1_waves * num_persistent_blocks,
                rem_tiles=rem_tiles,
                l2_block_m=l2_full_m // 2,
                l2_block_n=l2_n,
                sub_m=sub_m,
                sub_n=sub_n,
                factor=factor,
                n2_tiles=rem_tiles * factor,
                lo_only=(n1_waves == 0),
            )
    return None


def _conv_fp4_wasp_dual_kernel(
    batch,
    height,
    width,
    ic,
    oc,
    kernel_size,
    stride,
    dilation,
    padding,
    use_matrix_load_filter,
    consumer_waves,
    tile_shape,
    use_wdra,
    num_persistent_blocks,
    packed_int4_signed,
    output_fp4=False,
    output_scale_e8m0=127,
    group_oc_tiles_on_die=False,
    use_hytis=False,
    block_k_override=None,
    num_stages=2,
):
    _, output_h, output_w = _conv_geometry(height, width, kernel_size, kernel_size, stride, dilation, padding)
    pixels = batch * output_h * output_w
    sample_count = kernel_size * kernel_size
    block_m, block_n = tile_shape
    if block_k_override is not None:
        block_k = block_k_override
    else:
        block_k = 256 if (use_wdra and ic % 256 == 0) else 128
    group_waves = consumer_waves // 2
    group_threads = 64 * group_waves
    channel_tiles = (ic + block_k - 1) // block_k
    steps = sample_count * channel_tiles
    n_tiles = (oc + block_n - 1) // block_n
    m_tiles = (pixels + 2 * block_m - 1) // (2 * block_m)
    total_tiles = m_tiles * n_tiles
    persistent = num_persistent_blocks is not None
    # HyTiS two-level tail splitting supports 8-consumer (4+4) 2-stage and 4-stage schedules.
    hytis = _plan_hytis_tail(
        total_tiles, num_persistent_blocks, block_m, block_n, use_hytis and consumer_waves == 8 and num_stages in (2, 4), persistent, use_wdra
    )
    if hytis is not None and hytis["lo_only"]:
        grid_x = hytis["n2_tiles"]
    else:
        grid_x = min(num_persistent_blocks, total_tiles) if persistent else n_tiles
    grid_y = 1 if persistent else m_tiles
    group_oc_tiles_on_die = (
        group_oc_tiles_on_die
        and persistent
        and not (hytis is not None and hytis["lo_only"])
        and n_tiles > 1
        and grid_x % (2 * n_tiles) == 0
    )
    if use_hytis and persistent and not group_oc_tiles_on_die and not (hytis is not None and hytis["lo_only"]):
        active_l1_tiles = hytis["n1_tiles"] if hytis is not None else total_tiles
        tile_layout_kind, tile_layout_gs = _select_adaptive_tile_layout(
            m_tiles, n_tiles, grid_x, 2 * block_m, block_n, active_l1_tiles
        )
    else:
        tile_layout_kind, tile_layout_gs = "row", 1
    fp4 = T.float4_e2m1fn
    accum_dtype, gemm_annotations = _packed4_compute(packed_int4_signed)
    out_dtype = T.int8 if output_fp4 else accum_dtype
    out_shape = (m_tiles * 2 * block_m, n_tiles * block_n // 2) if output_fp4 else (pixels, oc)
    if group_waves == 4:
        fp4_store_fn = f"conv_fp4_epi::store_fp4_tile<{block_m // 2}, {block_n // 2}, 2>"
    else:
        # 2 consumer waves per group: TileLang splits (block_m, block_n) along M when block_m >= 64 -> 2x1 (WaveM=block_m//2, WaveN=block_n).
        fp4_store_fn = f"conv_fp4_epi::store_fp4_tile<{block_m // 2}, {block_n}, 2>"
    filter_shape = (oc, sample_count * ic) if use_matrix_load_filter else (oc, kernel_size, kernel_size, ic)
    stage_mask = num_stages - 1
    phase_shift = 1 if num_stages == 2 else 2
    period_mask = 2 * num_stages - 1
    if num_stages == 2:
        a0_free, a1_free, b_free = 0, 2, 4
        a0_ready, a1_ready, b_ready = 6, 8, 10
    else:
        # 4-stage unified barriers: 0..3 = stage_free (consumer_waves), 4..7 = stage_ready (group_waves) -> only 8 hw abarriers.
        stage_free, stage_ready = 0, 4
        a0_free, a1_free, b_free = stage_free, stage_free, stage_free
        a0_ready, a1_ready, b_ready = stage_ready, stage_ready, stage_ready
    consumer_ping_ebar, consumer_pong_ebar = 1, 2

    @T.macro
    def load_input(A, a_lds, slot, pixel_start, channel_block, sample_idx, plane_stride=1):
        load_slot = T.call_pure_extern("int32", "conv_fp4_epi::scoped_k_base", slot * plane_stride)
        T.img2col_load(
            A,
            a_lds[load_slot, :, :],
            output_coord=(pixel_start % output_w, pixel_start // output_w % output_h, pixel_start // (output_h * output_w)),
            filter_size=kernel_size,
            stride=stride,
            dilation=dilation,
            padding=padding,
            coffset=channel_block * (block_k // 128),
            sample_idx=sample_idx,
            annotations=_MANUAL_ASYNC,
        )

    @T.macro
    def produce(A, B, a0_lds, a1_lds, b_lds, pixel_start, channel_start, step_base, cur_bm, cur_bn, stride_a=1, stride_b=1):
        for channel_block in T.serial(channel_tiles, annotations={"tl.hcu_loop_unroll_disable": True}):
            for sample_idx in T.unroll(sample_count):
                step = step_base + channel_block * sample_count + sample_idx
                slot = step & stage_mask
                phase = (step >> phase_shift) & 1
                if num_stages == 2:
                    # Issue A0 -> B -> A1 using hardware abarrier_seq tracking (no vmcnt(0) stall).
                    T.abarrier_try_wait(a0_free + slot, phase)
                    T.abarrier_seq(a0_ready + slot)
                    load_input(A, a0_lds, slot, pixel_start, channel_block, sample_idx, stride_a)
                    T.abarrier_arrive(a0_ready + slot)

                    T.abarrier_try_wait(b_free + slot, phase)
                    T.abarrier_seq(b_ready + slot)
                    load_slot_b = T.call_pure_extern("int32", "conv_fp4_epi::scoped_k_base", slot * stride_b)
                    if use_matrix_load_filter:
                        filter_k_start = T.call_pure_extern(
                            "int32", "conv_fp4_epi::scoped_k_base", sample_idx * ic + channel_block * block_k
                        )
                        T.matrix_load(
                            B[channel_start : channel_start + cur_bn, filter_k_start : filter_k_start + block_k],
                            b_lds[load_slot_b, :, :],
                            bypass_l1=True,
                            annotations=_MANUAL_ASYNC,
                        )
                    else:
                        T.filter_load(
                            B,
                            b_lds[load_slot_b, :, :],
                            output_channel=channel_start,
                            coffset=channel_block * (block_k // 128),
                            sample_idx=sample_idx,
                            annotations=_MANUAL_ASYNC,
                        )
                    T.abarrier_arrive(b_ready + slot)

                    T.abarrier_try_wait(a1_free + slot, phase)
                    T.abarrier_seq(a1_ready + slot)
                    load_input(A, a1_lds, slot, pixel_start + cur_bm, channel_block, sample_idx, stride_a)
                    T.abarrier_arrive(a1_ready + slot)
                else:
                    # 4-stage unified per-slot barrier (8 hardware abarriers total).
                    T.abarrier_try_wait(stage_free + slot, phase)
                    T.abarrier_seq(stage_ready + slot)
                    load_input(A, a0_lds, slot, pixel_start, channel_block, sample_idx, stride_a)
                    load_slot_b = T.call_pure_extern("int32", "conv_fp4_epi::scoped_k_base", slot * stride_b)
                    if use_matrix_load_filter:
                        filter_k_start = T.call_pure_extern(
                            "int32", "conv_fp4_epi::scoped_k_base", sample_idx * ic + channel_block * block_k
                        )
                        T.matrix_load(
                            B[channel_start : channel_start + cur_bn, filter_k_start : filter_k_start + block_k],
                            b_lds[load_slot_b, :, :],
                            bypass_l1=True,
                            annotations=_MANUAL_ASYNC,
                        )
                    else:
                        T.filter_load(
                            B,
                            b_lds[load_slot_b, :, :],
                            output_channel=channel_start,
                            coffset=channel_block * (block_k // 128),
                            sample_idx=sample_idx,
                            annotations=_MANUAL_ASYNC,
                        )
                    load_input(A, a1_lds, slot, pixel_start + cur_bm, channel_block, sample_idx, stride_a)
                    T.abarrier_arrive(stage_ready + slot)
                T.sched_barrier(0)

    @T.macro
    def read_and_release(lds, fragment, slot, phase, ready, free, plane_stride=1):
        T.abarrier_try_wait(ready + slot, phase)
        T.ds_read_format(lds[slot * plane_stride, :, :], fragment)
        T.abarrier_arrive(free + slot)

    @T.macro
    def read_slot(a_lds, b_lds, a_frag, b_frag, slot, phase, a_free, a_ready, is_c0, stride_a=1, stride_b=1):
        if num_stages == 2:
            if is_c0:
                read_and_release(a_lds, a_frag, slot, phase, a_ready, a_free, stride_a)
                read_and_release(b_lds, b_frag, slot, phase, b_ready, b_free, stride_b)
            else:
                read_and_release(b_lds, b_frag, slot, phase, b_ready, b_free, stride_b)
                read_and_release(a_lds, a_frag, slot, phase, a_ready, a_free, stride_a)
        else:
            T.abarrier_try_wait(stage_ready + slot, phase)
            if is_c0:
                T.ds_read_format(a_lds[slot * stride_a, :, :], a_frag)
                T.ds_read_format(b_lds[slot * stride_b, :, :], b_frag)
            else:
                T.ds_read_format(b_lds[slot * stride_b, :, :], b_frag)
                T.ds_read_format(a_lds[slot * stride_a, :, :], a_frag)
            T.abarrier_arrive(stage_free + slot)

    @T.macro
    def consume_pair(
        a_lds, b_lds, accum, a_frag, b_frag, a_free, a_ready, is_c0, ping_slot, ping_phase, pong_slot, pong_phase, clear, stride_a=1, stride_b=1
    ):
        read_slot(a_lds, b_lds, a_frag, b_frag, ping_slot, ping_phase, a_free, a_ready, is_c0, stride_a, stride_b)
        if is_c0:
            T.ebarrier_arrive(consumer_ping_ebar, consumer_waves)
            T.call_extern("tl::set_prio<1>", dtype="void")
        else:
            T.ebarrier_sync_cnt(consumer_ping_ebar, consumer_waves)
            T.sched_barrier(0)
        T.gemm(a_frag, b_frag, accum, clear_accum=clear, transpose_B=True, annotations=gemm_annotations)
        if is_c0:
            T.call_extern("tl::set_prio<0>", dtype="void")
        else:
            T.sched_barrier(0)
            T.ebarrier_arrive(consumer_pong_ebar, consumer_waves)
            T.sched_barrier(0)
        read_slot(a_lds, b_lds, a_frag, b_frag, pong_slot, pong_phase, a_free, a_ready, is_c0, stride_a, stride_b)
        if is_c0:
            T.ebarrier_sync_cnt(consumer_pong_ebar, consumer_waves)
            T.call_extern("tl::set_prio<3>", dtype="void")
        else:
            T.call_extern("tl::set_prio<2>", dtype="void")
        T.gemm(a_frag, b_frag, accum, transpose_B=True, annotations=gemm_annotations)
        T.call_extern("tl::set_prio<0>", dtype="void")

    @T.macro
    def consume_tile(
        a_lds, b_lds, accum, a_frag, b_frag, O, pixel_start, channel_start, a_free, a_ready, is_c0, step_base, cur_bm, cur_bn, store_fn, stride_a=1, stride_b=1
    ):
        if num_stages == 2:
            ping_slot = 0 if (steps % 2 == 0) else (step_base & 1)
            pong_slot = 1 if (steps % 2 == 0) else (ping_slot ^ 1)
            ping_phase = step_base >> 1
            pong_phase = ping_phase if (steps % 2 == 0) else ((step_base + 1) >> 1)
            if steps >= 2:
                consume_pair(
                    a_lds, b_lds, accum, a_frag, b_frag, a_free, a_ready, is_c0,
                    ping_slot, ping_phase & 1, pong_slot, pong_phase & 1, True, stride_a, stride_b,
                )
            if steps >= 4:
                for pair in T.Serial(1, steps // 2, annotations={"tl.hcu_loop_unroll_disable": True}):
                    consume_pair(
                        a_lds, b_lds, accum, a_frag, b_frag, a_free, a_ready, is_c0,
                        ping_slot, (ping_phase + pair) & 1, pong_slot, (pong_phase + pair) & 1, False, stride_a, stride_b,
                    )
            if steps % 2:
                read_slot(a_lds, b_lds, a_frag, b_frag, ping_slot, (ping_phase + steps // 2) & 1, a_free, a_ready, is_c0, stride_a, stride_b)
                if (not is_c0) or persistent:
                    T.ebarrier_sync_cnt(consumer_ping_ebar, consumer_waves)
                else:
                    T.ebarrier_arrive(consumer_ping_ebar, consumer_waves)
                T.gemm(a_frag, b_frag, accum, clear_accum=(steps == 1), transpose_B=True, annotations=gemm_annotations)
        else:
            if steps >= 2:
                s0 = step_base
                s1 = step_base + 1
                consume_pair(
                    a_lds, b_lds, accum, a_frag, b_frag, a_free, a_ready, is_c0,
                    s0 & stage_mask, (s0 >> phase_shift) & 1, s1 & stage_mask, (s1 >> phase_shift) & 1, True, stride_a, stride_b,
                )
            if steps >= 4:
                for pair in T.Serial(1, steps // 2, annotations={"tl.hcu_loop_unroll_disable": True}):
                    s0 = step_base + pair * 2
                    s1 = s0 + 1
                    consume_pair(
                        a_lds, b_lds, accum, a_frag, b_frag, a_free, a_ready, is_c0,
                        s0 & stage_mask, (s0 >> phase_shift) & 1, s1 & stage_mask, (s1 >> phase_shift) & 1, False, stride_a, stride_b,
                    )
            if steps % 2:
                s_last = step_base + steps - 1
                read_slot(a_lds, b_lds, a_frag, b_frag, s_last & stage_mask, (s_last >> phase_shift) & 1, a_free, a_ready, is_c0, stride_a, stride_b)
                if (not is_c0) or persistent:
                    T.ebarrier_sync_cnt(consumer_ping_ebar, consumer_waves)
                else:
                    T.ebarrier_arrive(consumer_ping_ebar, consumer_waves)
                T.gemm(a_frag, b_frag, accum, clear_accum=(steps == 1), transpose_B=True, annotations=gemm_annotations)
        T.sched_barrier(0)
        T.call_extern("tl::set_prio<1>", dtype="void")
        if output_fp4:
            T.call_extern(
                store_fn,
                accum.data,
                O.data,
                n_tiles * block_n // 2,
                pixel_start,
                channel_start,
                group_waves if is_c0 else 2 * group_waves,
                T.int32(output_scale_e8m0),
                dtype="void",
            )
        else:
            T.copy(accum, O[pixel_start : pixel_start + cur_bm, channel_start : channel_start + cur_bn])
        T.call_extern("tl::set_prio<0>", dtype="void")

    alloc_bm = hytis["l2_block_m"] if (hytis is not None and hytis["lo_only"]) else block_m
    alloc_bn = hytis["l2_block_n"] if (hytis is not None and hytis["lo_only"]) else block_n

    @T.macro
    def consume(a_lds, b_lds, a_l2_lds, b_l2_lds, accum, O, block_x, block_y, pixel_offset, a_free, a_ready, is_c0):
        a_frag = T.alloc_fragment((alloc_bm, block_k), fp4)
        b_frag = T.alloc_fragment((alloc_bn, block_k), fp4)
        if num_stages == 2:
            T.abarrier_arrive(a_free)
            T.abarrier_arrive(a_free + 1)
            T.abarrier_arrive(b_free)
            T.abarrier_arrive(b_free + 1)
        else:
            T.abarrier_arrive(stage_free)
            T.abarrier_arrive(stage_free + 1)
            T.abarrier_arrive(stage_free + 2)
            T.abarrier_arrive(stage_free + 3)
        if hytis is not None:
            l2_bm = hytis["l2_block_m"]
            l2_bn = hytis["l2_block_n"]
            l2_stride_a = 1 if hytis["lo_only"] else (block_m // l2_bm)
            l2_stride_b = 1 if hytis["lo_only"] else (block_n // l2_bn)
            l2_store_fn = f"conv_fp4_epi::store_fp4_tile<{l2_bm // 2}, {l2_bn // 2}>"
            if not hytis["lo_only"]:
                for tile_iter in T.serial(hytis["n1_waves"]):
                    tile_id = block_x + tile_iter * grid_x
                    tile_m, tile_n = _map_tile_id_tir(tile_id, m_tiles, n_tiles, tile_layout_kind, tile_layout_gs)
                    pixel_start = tile_m * (2 * block_m) + pixel_offset
                    channel_start = tile_n * block_n
                    step_base = (tile_iter * (steps & period_mask)) & period_mask
                    consume_tile(
                        a_lds, b_lds, accum, a_frag, b_frag, O, pixel_start, channel_start, a_free, a_ready, is_c0, step_base, block_m, block_n, fp4_store_fn
                    )
            if hytis["lo_only"]:
                parent_id = block_x // hytis["factor"]
                parent_m, parent_n = _map_tile_id_tir(parent_id, m_tiles, n_tiles, tile_layout_kind, tile_layout_gs)
                sub_id = block_x % hytis["factor"]
                sub_m = sub_id // hytis["sub_n"]
                sub_n = sub_id % hytis["sub_n"]
                l2_pixel_offset = 0 if is_c0 else l2_bm
                l2_pixel_start = parent_m * (2 * block_m) + sub_m * (2 * l2_bm) + l2_pixel_offset
                l2_channel_start = parent_n * block_n + sub_n * l2_bn
                consume_tile(
                    a_l2_lds, b_l2_lds, accum, a_frag, b_frag, O, l2_pixel_start, l2_channel_start, a_free, a_ready, is_c0, 0, l2_bm, l2_bn, l2_store_fn, 1, 1
                )
            elif block_x < hytis["n2_tiles"]:
                accum_l2 = T.alloc_fragment((l2_bm, l2_bn), accum_dtype)
                a_frag_l2 = T.alloc_fragment((l2_bm, block_k), fp4)
                b_frag_l2 = T.alloc_fragment((l2_bn, block_k), fp4)
                parent_id = hytis["n1_tiles"] + block_x // hytis["factor"]
                parent_m, parent_n = _map_tile_id_tir(parent_id, m_tiles, n_tiles, tile_layout_kind, tile_layout_gs)
                sub_id = block_x % hytis["factor"]
                sub_m = sub_id // hytis["sub_n"]
                sub_n = sub_id % hytis["sub_n"]
                l2_pixel_offset = 0 if is_c0 else l2_bm
                l2_pixel_start = parent_m * (2 * block_m) + sub_m * (2 * l2_bm) + l2_pixel_offset
                l2_channel_start = parent_n * block_n + sub_n * l2_bn
                l2_step_base = (hytis["n1_waves"] * (steps & period_mask)) & period_mask
                consume_tile(
                    a_l2_lds, b_l2_lds, accum_l2, a_frag_l2, b_frag_l2, O, l2_pixel_start, l2_channel_start, a_free, a_ready, is_c0, l2_step_base, l2_bm, l2_bn, l2_store_fn, l2_stride_a, l2_stride_b
                )
        else:
            tile_count = 1 if (not persistent or total_tiles == grid_x) else T.ceildiv(total_tiles - block_x, grid_x)
            for tile_iter in T.serial(tile_count):
                tile_id = block_x + tile_iter * grid_x
                if persistent:
                    tile_m, tile_n = _map_tile_id_tir(tile_id, m_tiles, n_tiles, tile_layout_kind, tile_layout_gs)
                else:
                    tile_m, tile_n = block_y, block_x
                pixel_start = tile_m * (2 * block_m) + pixel_offset
                channel_start = tile_n * block_n
                step_base = (tile_iter * (steps & period_mask)) & period_mask
                consume_tile(
                    a_lds, b_lds, accum, a_frag, b_frag, O, pixel_start, channel_start, a_free, a_ready, is_c0, step_base, block_m, block_n, fp4_store_fn
                )

    @T.prim_func
    def main(
        A: T.Tensor((batch, height, width, ic), fp4),
        B: T.Tensor(filter_shape, fp4),
        O: T.Tensor(out_shape, out_dtype),
    ):
        with T.Kernel(grid_x, grid_y, threads=3 * group_threads) as (raw_block_x, block_y):
            block_x = (
                (raw_block_x // (2 * n_tiles) * 2 + raw_block_x % 2) * n_tiles + raw_block_x // 2 % n_tiles
                if group_oc_tiles_on_die
                else raw_block_x
            )
            a0_lds = T.alloc_shared((num_stages, alloc_bm, block_k), fp4)
            a1_lds = T.alloc_shared((num_stages, alloc_bm, block_k), fp4)
            b_lds = T.alloc_shared((num_stages, alloc_bn, block_k), fp4)
            if hytis is not None and not hytis["lo_only"]:
                a0_l2_lds = T.view(a0_lds, (num_stages * (block_m // hytis["l2_block_m"]), hytis["l2_block_m"], block_k))
                a1_l2_lds = T.view(a1_lds, (num_stages * (block_m // hytis["l2_block_m"]), hytis["l2_block_m"], block_k))
                b_l2_lds = T.view(b_lds, (num_stages * (block_n // hytis["l2_block_n"]), hytis["l2_block_n"], block_k))
            else:
                a0_l2_lds = a0_lds
                a1_l2_lds = a1_lds
                b_l2_lds = b_lds
            accum0 = T.alloc_fragment((alloc_bm, alloc_bn), accum_dtype)
            accum1 = T.alloc_fragment((alloc_bm, alloc_bn), accum_dtype)
            thread = T.get_thread_binding()
            if num_stages == 2:
                T.abarrier_init(a0_free, group_waves)
                T.abarrier_init(a0_free + 1, group_waves)
                T.abarrier_init(a1_free, group_waves)
                T.abarrier_init(a1_free + 1, group_waves)
                T.abarrier_init(b_free, consumer_waves)
                T.abarrier_init(b_free + 1, consumer_waves)
                T.abarrier_init(a0_ready, group_waves)
                T.abarrier_init(a0_ready + 1, group_waves)
                T.abarrier_init(a1_ready, group_waves)
                T.abarrier_init(a1_ready + 1, group_waves)
                T.abarrier_init(b_ready, group_waves)
                T.abarrier_init(b_ready + 1, group_waves)
            else:
                T.abarrier_init(stage_free, consumer_waves)
                T.abarrier_init(stage_free + 1, consumer_waves)
                T.abarrier_init(stage_free + 2, consumer_waves)
                T.abarrier_init(stage_free + 3, consumer_waves)
                T.abarrier_init(stage_ready, group_waves)
                T.abarrier_init(stage_ready + 1, group_waves)
                T.abarrier_init(stage_ready + 2, group_waves)
                T.abarrier_init(stage_ready + 3, group_waves)
            with T.attr(0, "pragma_import_c", _FP4_STORE_SOURCE):
                T.ebarrier_sync_cnt(0, 3 * group_waves)

            if thread < group_threads:
                if use_wdra:
                    T.set_max_nreg(16, 0)
                if hytis is not None:
                    l2_bm = hytis["l2_block_m"]
                    l2_bn = hytis["l2_block_n"]
                    if not hytis["lo_only"]:
                        for tile_iter in T.serial(hytis["n1_waves"]):
                            tile_id = block_x + tile_iter * grid_x
                            tile_m, tile_n = _map_tile_id_tir(tile_id, m_tiles, n_tiles, tile_layout_kind, tile_layout_gs)
                            step_base = (tile_iter * (steps & period_mask)) & period_mask
                            produce(A, B, a0_lds, a1_lds, b_lds, tile_m * (2 * block_m), tile_n * block_n, step_base, block_m, block_n)
                    if hytis["lo_only"]:
                        parent_id = block_x // hytis["factor"]
                        parent_m, parent_n = _map_tile_id_tir(parent_id, m_tiles, n_tiles, tile_layout_kind, tile_layout_gs)
                        sub_id = block_x % hytis["factor"]
                        sub_m = sub_id // hytis["sub_n"]
                        sub_n = sub_id % hytis["sub_n"]
                        l2_pixel_start = parent_m * (2 * block_m) + sub_m * (2 * l2_bm)
                        l2_channel_start = parent_n * block_n + sub_n * l2_bn
                        produce(A, B, a0_l2_lds, a1_l2_lds, b_l2_lds, l2_pixel_start, l2_channel_start, 0, l2_bm, l2_bn, 1, 1)
                    elif block_x < hytis["n2_tiles"]:
                        parent_id = hytis["n1_tiles"] + block_x // hytis["factor"]
                        parent_m, parent_n = _map_tile_id_tir(parent_id, m_tiles, n_tiles, tile_layout_kind, tile_layout_gs)
                        sub_id = block_x % hytis["factor"]
                        sub_m = sub_id // hytis["sub_n"]
                        sub_n = sub_id % hytis["sub_n"]
                        l2_pixel_start = parent_m * (2 * block_m) + sub_m * (2 * l2_bm)
                        l2_channel_start = parent_n * block_n + sub_n * l2_bn
                        l2_step_base = (hytis["n1_waves"] * (steps & period_mask)) & period_mask
                        produce(A, B, a0_l2_lds, a1_l2_lds, b_l2_lds, l2_pixel_start, l2_channel_start, l2_step_base, l2_bm, l2_bn, block_m // l2_bm, block_n // l2_bn)
                else:
                    p_tile_count = 1 if (not persistent or total_tiles == grid_x) else T.ceildiv(total_tiles - block_x, grid_x)
                    for tile_iter in T.serial(p_tile_count):
                        tile_id = block_x + tile_iter * grid_x
                        if persistent:
                            tile_m, tile_n = _map_tile_id_tir(tile_id, m_tiles, n_tiles, tile_layout_kind, tile_layout_gs)
                        else:
                            tile_m, tile_n = block_y, block_x
                        step_base = (tile_iter * (steps & period_mask)) & period_mask
                        produce(A, B, a0_lds, a1_lds, b_lds, tile_m * (2 * block_m), tile_n * block_n, step_base, block_m, block_n)
            elif thread < 2 * group_threads:
                if use_wdra:
                    T.set_max_nreg(244 if group_waves == 4 else 224, 0)
                consume(a0_lds, b_lds, a0_l2_lds, b_l2_lds, accum0, O, block_x, block_y, 0, a0_free, a0_ready, True)
            else:
                if use_wdra:
                    T.set_max_nreg(244 if group_waves == 4 else 224, 0)
                consume(a1_lds, b_lds, a1_l2_lds, b_l2_lds, accum1, O, block_x, block_y, block_m, a1_free, a1_ready, False)

    return main


def compile_packed4_kernel(
    arch,
    kernel_args,
    *,
    use_wasp,
    tile_shape,
    consumer_waves,
    use_wdra,
    grid,
    signed,
    output_fp4,
    scale,
    group_oc_tiles_on_die=False,
    use_hytis=False,
    block_k_override=None,
    num_stages=2,
):
    program = _conv_fp4_kernel
    args = (*kernel_args, signed)
    configs = {}
    flags = None
    if use_wasp:
        configs[tl.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC] = True
        program = _conv_fp4_wasp_kernel
    if tile_shape is not None:
        program = _conv_fp4_wasp_dual_kernel
        args = (
            *kernel_args,
            consumer_waves,
            tile_shape,
            use_wdra,
            grid,
            signed,
            output_fp4,
            scale,
            group_oc_tiles_on_die,
            use_hytis,
            block_k_override,
            num_stages,
        )
    if use_wdra:
        configs[tl.PassConfigKey.TL_ENABLE_HCU_WDRA] = True
        flags = [
            "-mllvm=-turn-off-wdra-trap-handler=true",
            "-Xarch_device",
            "-falign-functions=4096",
        ]
    return tl.jit(program, out_idx=[-1], target={"kind": "hcu", "mcpu": arch}, pass_configs=configs, compile_flags=flags)(*args)
