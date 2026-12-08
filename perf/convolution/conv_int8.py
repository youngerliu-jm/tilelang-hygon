# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT
"""HCU INT8 WASP convolution with FP32 bias/ReLU and optional requantization."""

import math

import tilelang as tl
import tilelang.hcu.language as T
from tilelang import tvm

from perf.convolution.conv_wasp import (
    A_FREE_PING,
    A_FREE_PONG,
    A_READY_PING,
    A_READY_PONG,
    A1_FREE_PING,
    A1_FREE_PONG,
    A1_READY_PING,
    A1_READY_PONG,
    B_FREE_PING,
    B_FREE_PONG,
    B_READY_PING,
    B_READY_PONG,
    CONSUMER_PING_EBAR_ID,
    CONSUMER_PONG_EBAR_ID,
    CONV_WASP_PASS_CONFIGS,
    CONV_WASP_SOURCE,
    EBAR_ID,
    _conv_geometry,
)


INT8_STORE_SOURCE = r"""
namespace int8_conv {

TL_DEVICE int32_t requant_to_int(float rounded) {
  // Keep this conversion in a full VGPR. gfx946 PMD mis-simulates the
  // SDWA byte destination that the compiler can pick for an INT8 cast.
  int32_t result;
  asm("v_cvt_i32_f32 %0, %1" : "=v"(result) : "v"(rounded));
  return result;
}

template <int BlockM, int BlockN, bool CheckM, bool CheckN>
TL_DEVICE void dequant_store(const int32_t *src, const float *weight_scale,
                             const float *bias, float activation_scale,
                             ::tl::half_t *dst, int stride, int rows, int m_base,
                             int n_base, int wave_base) {
  constexpr int AtomCols = BlockN / 2 / 32;
  static_assert(AtomCols == 2 || AtomCols == 4);
  float scales[AtomCols * 2];
  ::tl::static_for<0, AtomCols * 2, 1>{}([&](auto j) {
    scales[j.value] = activation_scale * weight_scale[j.value];
  });
  // Use the shared B16 matrix-store writer after FP32 dequantization and ReLU.
  conv_wasp::pack_store_converted<BlockM, BlockN, 2, CheckM, CheckN, true>(
      dst, stride, rows, m_base, n_base, wave_base, [&](auto source, auto packed) {
        constexpr int col = ((packed.value / 16) % AtomCols) * 2 + packed.value % 2;
        const float value = fmaf(static_cast<float>(src[source.value]),
                                 scales[col], bias[col]);
        return static_cast<::tl::half_t>(max(value, 0.0f));
      });
}

template <int BlockM, int BlockN, bool CheckM, bool CheckN>
TL_DEVICE void requant_store(const int32_t *src, const float *weight_scale,
                             const float *bias, float activation_scale,
                             float output_inv_scale, int8_t *dst, int stride,
                             int rows, int m_base, int n_base, int wave_base) {
  constexpr int WaveM = BlockM / 2, WaveN = BlockN / 2;
  constexpr int AtomCols = WaveN / 64;
  const int wave = ::tl::get_warp_id() - wave_base;
  float scales[AtomCols * 4];
  float scaled_bias[AtomCols * 4];
  const float combined_scale = activation_scale * output_inv_scale;
  ::tl::static_for<0, AtomCols * 4, 1>{}([&](auto j) {
    scales[j.value] = combined_scale * weight_scale[j.value];
    scaled_bias[j.value] = bias[j.value] * output_inv_scale;
  });
  ::tl::static_for<0, (WaveM / 32) * AtomCols, 1>{}([&](auto atom) {
    constexpr int row_atom = atom.value / AtomCols;
    constexpr int col_atom = atom.value % AtomCols;
    ::tl::int32x8_t packed;
    ::tl::static_for<0, 8, 1>{}([&](auto row) {
      auto convert = [&](auto col) {
        constexpr int source = ((row_atom * 2 + row.value / 4) * AtomCols + col_atom) * 16
                               + col.value * 4 + row.value % 4;
        constexpr int scale_col = col_atom * 4 + col.value;
        const float value = fmaf(static_cast<float>(src[source]),
                                 scales[scale_col], scaled_bias[scale_col]);
        float clamped;
        asm("v_med3_f32 %0, %1, 0, %2" : "=v"(clamped)
            : "v"(value), "s"(127.0f));
        // The packed conversion truncates, so round before packing.
        return nearbyintf(clamped);
      };
      unsigned bytes;
      asm("v_cvt_pk_i8_f32 %0, %1, %2, 0" : "=v"(bytes)
          : "v"(convert(::tl::number<0>{})), "v"(convert(::tl::number<1>{})));
      asm("v_cvt_pk_i8_f32 %0, %1, %2, %3 op_sel:[0,0,0,1]" : "=v"(bytes)
          : "v"(convert(::tl::number<2>{})), "v"(convert(::tl::number<3>{})), "v"(bytes));
      packed[row.value] = bytes;
    });
    const int m = m_base + wave % 2 * WaveM + row_atom * 32;
    const int n = n_base + wave / 2 * WaveN + col_atom * 64;
    // A transposed B8 store atom covers 32 output rows and 64 channels.
    const int mf = CheckM ? conv_wasp::scalar_store_filter<32>(m - rows + 32) : 0;
    const int nf = CheckN ? conv_wasp::scalar_store_filter<64>(n - stride + 64) : 0;
    const uintptr_t address = reinterpret_cast<uintptr_t>(dst) +
                              static_cast<int64_t>(m) * stride + n;
    const auto resource = ::tl::mls::make_mls_resource(
        reinterpret_cast<const void *>(address), stride, nf, mf,
        ::tl::mls::detail::mfmt_traits<4>::value);
    asm volatile("matrix_store_64x32_b8 %0, %1 t r" :: "v"(packed), "s"(resource) : "memory");
    __builtin_amdgcn_sched_barrier(0);
  });
}

// 16-row per-wave coalesced store for HyTiS 64x128 tail tiles (BlockM=32, BlockN=128).
// Under trans_c=1 (lit=0), each lane already holds contiguous Alt2 (2x FP16) or Alt4 (4x INT8)
// channels for rows r*4 + (lane >> 4), so no ds_bpermute or LDS staging is needed.
template <int BlockM, int BlockN, bool CheckM, bool CheckN>
TL_DEVICE void dequant_store_m32(const int32_t *src, const float *weight_scale,
                                 const float *bias, float activation_scale,
                                 ::tl::half_t *dst, int stride, int rows,
                                 int m_base, int n_base, int wave_base) {
  static_assert(BlockM == 32 && BlockN == 128);
  const int wave = ::tl::get_warp_id() - wave_base;
  const int lane = ::tl::get_lane_id();
  const int wm = wave % 2, wn = wave / 2;
  const int row_base = m_base + wm * 16 + (lane >> 4);
  const int col_base = n_base + wn * 64 + (lane & 15) * 2;
  float scales[4];
  ::tl::static_for<0, 4, 1>{}([&](auto j) {
    scales[j.value] = activation_scale * weight_scale[j.value];
  });
  ::tl::static_for<0, 2, 1>{}([&](auto col_atom) {
    const int n = col_base + col_atom.value * 32;
    ::tl::static_for<0, 4, 1>{}([&](auto r) {
      const int m = row_base + r.value * 4;
      if (!CheckM || m < rows) {
        constexpr int s0 = col_atom.value * 8 + r.value;
        constexpr int s1 = col_atom.value * 8 + 4 + r.value;
        constexpr int c0 = col_atom.value * 2;
        constexpr int c1 = col_atom.value * 2 + 1;
        const float v0 = fmaf(static_cast<float>(src[s0]), scales[c0], bias[c0]);
        const float v1 = fmaf(static_cast<float>(src[s1]), scales[c1], bias[c1]);
        ::tl::half_t h0 = static_cast<::tl::half_t>(max(v0, 0.0f));
        ::tl::half_t h1 = static_cast<::tl::half_t>(max(v1, 0.0f));
        ::tl::half_t *row_ptr = dst + static_cast<int64_t>(m) * stride + n;
        if (!CheckN || n + 2 <= stride) {
          ::tl::half_t pair[2] = {h0, h1};
          *reinterpret_cast<unsigned int *>(row_ptr) = *reinterpret_cast<unsigned int *>(pair);
        } else if (n < stride) {
          row_ptr[0] = h0;
        }
      }
    });
  });
}

template <int BlockM, int BlockN, bool CheckM, bool CheckN>
TL_DEVICE void requant_store_m32(const int32_t *src, const float *weight_scale,
                                 const float *bias, float activation_scale,
                                 float output_inv_scale, int8_t *dst, int stride,
                                 int rows, int m_base, int n_base, int wave_base) {
  static_assert(BlockM == 32 && BlockN == 128);
  const int wave = ::tl::get_warp_id() - wave_base;
  const int lane = ::tl::get_lane_id();
  const int wm = wave % 2, wn = wave / 2;
  const int row_base = m_base + wm * 16 + (lane >> 4);
  const int n = n_base + wn * 64 + (lane & 15) * 4;
  float scales[4];
  float scaled_bias[4];
  const float combined_scale = activation_scale * output_inv_scale;
  ::tl::static_for<0, 4, 1>{}([&](auto j) {
    scales[j.value] = combined_scale * weight_scale[j.value];
    scaled_bias[j.value] = bias[j.value] * output_inv_scale;
  });
  ::tl::static_for<0, 4, 1>{}([&](auto r) {
    const int m = row_base + r.value * 4;
    if (!CheckM || m < rows) {
      auto convert = [&](auto col) {
        constexpr int source = col.value * 4 + r.value;
        const float value = fmaf(static_cast<float>(src[source]),
                                 scales[col.value], scaled_bias[col.value]);
        float clamped;
        asm("v_med3_f32 %0, %1, 0, %2" : "=v"(clamped)
            : "v"(value), "s"(127.0f));
        return nearbyintf(clamped);
      };
      unsigned bytes;
      asm("v_cvt_pk_i8_f32 %0, %1, %2, 0" : "=v"(bytes)
          : "v"(convert(::tl::number<0>{})), "v"(convert(::tl::number<1>{})));
      asm("v_cvt_pk_i8_f32 %0, %1, %2, %3 op_sel:[0,0,0,1]" : "=v"(bytes)
          : "v"(convert(::tl::number<2>{})), "v"(convert(::tl::number<3>{})), "v"(bytes));
      int8_t *row_ptr = dst + static_cast<int64_t>(m) * stride + n;
      if (!CheckN || n + 4 <= stride) {
        *reinterpret_cast<unsigned int *>(row_ptr) = bytes;
      } else {
        ::tl::static_for<0, 4, 1>{}([&](auto c) {
          if (n + c.value < stride) {
            row_ptr[c.value] = static_cast<int8_t>((bytes >> (c.value * 8)) & 0xffu);
          }
        });
      }
    }
  });
}

} // namespace int8_conv
"""


INT8_STEM_MMAC_SOURCE = r"""
#include <tl_templates/hcu/core.hpp>
namespace int8_mmac_stem {

using i32x2_t = int32_t __attribute__((ext_vector_type(2)));
using i32x4_t = int32_t __attribute__((ext_vector_type(4)));

TL_DEVICE uint32_t pack4_i8(int8_t b0, int8_t b1, int8_t b2, int8_t b3) {
  return static_cast<uint32_t>(static_cast<uint8_t>(b0)) |
         (static_cast<uint32_t>(static_cast<uint8_t>(b1)) << 8) |
         (static_cast<uint32_t>(static_cast<uint8_t>(b2)) << 16) |
         (static_cast<uint32_t>(static_cast<uint8_t>(b3)) << 24);
}

// Lightweight non-WASP BK=32 MMAC kernel for 3x3 IC=1 stem convolutions:
// - Single-step 16x16x32 INT8 MMAC (K=9 packed into k=0..8, k=9..31 zero).
// - Each Wave64 holds its assigned N-tiles' packed weights in VGPRs.
// - Scales and biases live in LDS (16-way broadcast -> 0 bank conflicts).
// - Output C uses lit=1, lts=0 layout so each lane holds 4 contiguous OC
//   channels for direct coalesced global stores.
template <int N, int H, int W, int OC, int OH, int OW, int STRIDE, int PAD,
          int THREADS, int WAVES_PER_M, bool REQUANT>
TL_DEVICE void conv3x3_ic1_mmac_bk32_kernel(
    const int8_t *__restrict__ A,
    const int8_t *__restrict__ B,
    const float *__restrict__ ActivationScale,
    const float *__restrict__ WeightScale,
    const float *__restrict__ Bias,
    const float *__restrict__ OutputInvScale,
    void *__restrict__ O_void,
    int grid_size) {
  static_assert(THREADS % 64 == 0);
  constexpr int WAVES_PER_CTA = THREADS / 64;
  static_assert(WAVES_PER_CTA % WAVES_PER_M == 0);
  constexpr int M_GROUPS_PER_CTA = WAVES_PER_CTA / WAVES_PER_M;
  constexpr int M = N * OH * OW;
  constexpr int M_TILES = (M + 15) / 16;
  constexpr int TOTAL_N_TILES = (OC + 15) / 16;
  constexpr int N_TILES_PER_WAVE = (TOTAL_N_TILES + WAVES_PER_M - 1) / WAVES_PER_M;
  constexpr int OC_PAD = TOTAL_N_TILES * 16;

  __shared__ __align__(16) float scale_lds[OC_PAD];
  __shared__ __align__(16) float bias_lds[OC_PAD];

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 63;
  const int lane_m = lane & 15;
  const int k_group = lane >> 4;
  const int wave_in_cta = tid >> 6;
  const int m_group_in_cta = wave_in_cta / WAVES_PER_M;
  const int n_wave_idx = wave_in_cta % WAVES_PER_M;
  const int bid = static_cast<int>(blockIdx.x);

  const float act_scale = ActivationScale[0];
  const float out_inv_scale = REQUANT ? OutputInvScale[0] : 1.0f;
  const float comb_scale = REQUANT ? (act_scale * out_inv_scale) : act_scale;

  for (int oc = tid; oc < OC_PAD; oc += THREADS) {
    if (oc < OC) {
      scale_lds[oc] = comb_scale * WeightScale[oc];
      bias_lds[oc] = REQUANT ? (Bias[oc] * out_inv_scale) : Bias[oc];
    } else {
      scale_lds[oc] = 0.0f;
      bias_lds[oc] = 0.0f;
    }
  }
  __syncthreads();

  const int n_tile_start = n_wave_idx * N_TILES_PER_WAVE;
  i32x2_t b_frags[N_TILES_PER_WAVE];
  #pragma unroll
  for (int t = 0; t < N_TILES_PER_WAVE; ++t) {
    const int nt = n_tile_start + t;
    const int oc = nt * 16 + lane_m;
    i32x2_t bf = {0, 0};
    if (nt < TOTAL_N_TILES && oc < OC && k_group < 2) {
      const int8_t *wptr = B + oc * 9;
      if (k_group == 0) {
        bf[0] = static_cast<int32_t>(pack4_i8(wptr[0], wptr[1], wptr[2], wptr[3]));
        bf[1] = static_cast<int32_t>(pack4_i8(wptr[4], wptr[5], wptr[6], wptr[7]));
      } else {
        bf[0] = static_cast<int32_t>(pack4_i8(wptr[8], 0, 0, 0));
        bf[1] = 0;
      }
    }
    b_frags[t] = bf;
  }

  const int total_m_groups = grid_size * M_GROUPS_PER_CTA;
  const int init_m_tile = bid * M_GROUPS_PER_CTA + m_group_in_cta;

  for (int mt = init_m_tile; mt < M_TILES; mt += total_m_groups) {
    const int m = mt * 16 + lane_m;
    i32x2_t a_frag = {0, 0};
    if (m < M && k_group < 2) {
      const int ow = m % OW;
      const int tmp = m / OW;
      const int oh = tmp % OH;
      const int n = tmp / OH;
      const int ih0 = oh * STRIDE - PAD;
      const int iw0 = ow * STRIDE - PAD;
      const int8_t *a_batch = A + static_cast<int64_t>(n) * (H * W);
      auto load_a = [&](int ih, int iw) -> int8_t {
        if (static_cast<unsigned>(ih) < static_cast<unsigned>(H) &&
            static_cast<unsigned>(iw) < static_cast<unsigned>(W)) {
          return a_batch[ih * W + iw];
        }
        return 0;
      };
      if (k_group == 0) {
        const int8_t a00 = load_a(ih0 + 0, iw0 + 0);
        const int8_t a01 = load_a(ih0 + 0, iw0 + 1);
        const int8_t a02 = load_a(ih0 + 0, iw0 + 2);
        const int8_t a10 = load_a(ih0 + 1, iw0 + 0);
        const int8_t a11 = load_a(ih0 + 1, iw0 + 1);
        const int8_t a12 = load_a(ih0 + 1, iw0 + 2);
        const int8_t a20 = load_a(ih0 + 2, iw0 + 0);
        const int8_t a21 = load_a(ih0 + 2, iw0 + 1);
        a_frag[0] = static_cast<int32_t>(pack4_i8(a00, a01, a02, a10));
        a_frag[1] = static_cast<int32_t>(pack4_i8(a11, a12, a20, a21));
      } else {
        const int8_t a22 = load_a(ih0 + 2, iw0 + 2);
        a_frag[0] = static_cast<int32_t>(pack4_i8(a22, 0, 0, 0));
        a_frag[1] = 0;
      }
    }

    const int64_t row_off = static_cast<int64_t>(m) * OC;

    #pragma unroll
    for (int t0 = 0; t0 < N_TILES_PER_WAVE; t0 += 4) {
      i32x4_t acc[4];
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int t = t0 + u;
        if (t < N_TILES_PER_WAVE && (n_tile_start + t) < TOTAL_N_TILES) {
          i32x4_t zero = {0, 0, 0, 0};
          acc[u] = __builtin_hcu_mmac_i32_16x16x32_i8_lit_clamp_lts(
              a_frag, b_frags[t], zero, 1, 0, 0);
        }
      }

      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int t = t0 + u;
        const int nt = n_tile_start + t;
        if (t < N_TILES_PER_WAVE && nt < TOTAL_N_TILES) {
          const int oc_base = nt * 16 + k_group * 4;
          const float4 sc = *reinterpret_cast<const float4 *>(&scale_lds[oc_base]);
          const float4 bi = *reinterpret_cast<const float4 *>(&bias_lds[oc_base]);
          if (m < M) {
            if constexpr (REQUANT) {
              auto conv_rq = [](int32_t v, float s, float b) -> float {
                const float val = fmaf(static_cast<float>(v), s, b);
                float clamped;
                asm("v_med3_f32 %0, %1, 0, %2" : "=v"(clamped) : "v"(val), "s"(127.0f));
                return nearbyintf(clamped);
              };
              unsigned bytes;
              asm("v_cvt_pk_i8_f32 %0, %1, %2, 0" : "=v"(bytes)
                  : "v"(conv_rq(acc[u][0], sc.x, bi.x)),
                    "v"(conv_rq(acc[u][1], sc.y, bi.y)));
              asm("v_cvt_pk_i8_f32 %0, %1, %2, %3 op_sel:[0,0,0,1]" : "=v"(bytes)
                  : "v"(conv_rq(acc[u][2], sc.z, bi.z)),
                    "v"(conv_rq(acc[u][3], sc.w, bi.w)),
                    "v"(bytes));
              int8_t *out_ptr = reinterpret_cast<int8_t *>(O_void) + row_off + oc_base;
              if constexpr (OC % 4 == 0) {
                if (oc_base + 4 <= OC) {
                  *reinterpret_cast<unsigned int *>(out_ptr) = bytes;
                }
              } else {
                if (oc_base + 4 <= OC) {
                  *reinterpret_cast<unsigned int *>(out_ptr) = bytes;
                } else if (oc_base < OC) {
                  #pragma unroll
                  for (int c = 0; c < 4; ++c) {
                    if (oc_base + c < OC) {
                      out_ptr[c] = static_cast<int8_t>((bytes >> (c * 8)) & 0xffu);
                    }
                  }
                }
              }
            } else {
              const float v0 = fmaf(static_cast<float>(acc[u][0]), sc.x, bi.x);
              const float v1 = fmaf(static_cast<float>(acc[u][1]), sc.y, bi.y);
              const float v2 = fmaf(static_cast<float>(acc[u][2]), sc.z, bi.z);
              const float v3 = fmaf(static_cast<float>(acc[u][3]), sc.w, bi.w);
              ::tl::half_t h[4] = {
                  static_cast<::tl::half_t>(max(v0, 0.0f)),
                  static_cast<::tl::half_t>(max(v1, 0.0f)),
                  static_cast<::tl::half_t>(max(v2, 0.0f)),
                  static_cast<::tl::half_t>(max(v3, 0.0f)),
              };
              ::tl::half_t *out_ptr = reinterpret_cast<::tl::half_t *>(O_void) + row_off + oc_base;
              if constexpr (OC % 4 == 0) {
                if (oc_base + 4 <= OC) {
                  *reinterpret_cast<uint64_t *>(out_ptr) = *reinterpret_cast<uint64_t *>(h);
                }
              } else {
                if (oc_base + 4 <= OC) {
                  *reinterpret_cast<uint64_t *>(out_ptr) = *reinterpret_cast<uint64_t *>(h);
                } else if (oc_base < OC) {
                  #pragma unroll
                  for (int c = 0; c < 4; ++c) {
                    if (oc_base + c < OC) {
                      out_ptr[c] = h[c];
                    }
                  }
                }
              }
            }
          }
        }
      }
    }
  }
}

}  // namespace int8_mmac_stem
"""


def _int8_geometry(n, h, w, ic, oc, kernel_size, stride, dilation, padding):
    if any(type(extent) is not int or not 1 <= extent <= 65535 for extent in (n, h, w, ic, oc)):
        raise ValueError("TLS N/H/W/IC/OC must be static integers in [1, 65535]")
    padding, oh, ow = _conv_geometry(h, w, kernel_size, kernel_size, stride, dilation, padding)
    if max(oh, ow) > 65535:
        raise ValueError("TLS output H/W must fit in 16 bits")
    if n * oh * ow > 2**31 - 1:
        raise ValueError("the output pixel count must fit in signed 32 bits")
    if kernel_size * kernel_size * ic * 128**2 > 2**31 - 1:
        raise ValueError("the INT8 reduction can overflow an INT32 accumulator")
    return padding, oh, ow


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


def _plan_int8_hytis_tail(
    total_blocks, num_persistent_blocks, block_M, block_N, use_hytis, num_stages, allow_m64=True
):
    """Plan HyTiS two-level (or LO-only) tail split for INT8 WASP.

    Prefers 64x128 (factor=8) when the coalesced 16-row C++ epilogue is available,
    falling back to 128x128 (factor=4) for larger tails or use_dsl_matrix_store.
    """
    if not (use_hytis and num_stages in (2, 4) and block_M == 256 and block_N in (128, 256)):
        return None
    n1_waves, rem_tiles = divmod(total_blocks, num_persistent_blocks)
    if rem_tiles == 0:
        return None
    candidates = ((64, 128), (128, 128)) if allow_m64 else ((128, 128),)
    for l2_block_m, l2_block_n in candidates:
        if block_M % l2_block_m != 0 or block_N % l2_block_n != 0:
            continue
        sub_m, sub_n = block_M // l2_block_m, block_N // l2_block_n
        factor = sub_m * sub_n
        if factor > 1 and rem_tiles * factor <= num_persistent_blocks:
            return dict(
                n1_waves=n1_waves,
                n1_tiles=n1_waves * num_persistent_blocks,
                rem_tiles=rem_tiles,
                l2_block_m=l2_block_m,
                l2_half_m=l2_block_m // 2,
                l2_block_n=l2_block_n,
                sub_m=sub_m,
                sub_n=sub_n,
                factor=factor,
                n2_tiles=rem_tiles * factor,
                lo_only=(n1_waves == 0),
            )
    return None


@tl.jit(
    out_idx=[-1],
    pass_configs={**CONV_WASP_PASS_CONFIGS, tl.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True},
)
def conv_int8_bias_relu(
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
    num_persistent_blocks: int = 48,
    use_matrix_load_filter: bool = True,
    k_stagger_groups: int = 0,
    requantize: bool = False,
    use_dsl_matrix_store: bool = False,
    group_oc_tiles_on_die: bool = False,
    use_hytis: bool = False,
):
    """Compile NHWC x OC/KH/KW/IC convolution with a flattened output.

    Use symmetric INT8 inputs with zero point 0, a scalar FP32 activation
    scale, and one FP32 weight scale and bias per output channel. Accumulate
    all filter taps and input channels in INT32, then apply scale, bias and
    ReLU in FP32 before converting to FP16. For requantize=True an additional
    scalar FP32 inverse output scale after bias selects symmetric INT8 output
    with nearest-even rounding and saturation.
    The default two-stage 256x256x128 tile uses 128 KiB of LDS, with four
    producer waves feeding two consumer groups. The producers load aligned
    weight tiles with MLS and bypass L1 by default. FP16 output uses Alt2
    weight reads and B16 matrix stores. INT8 output uses Alt4 weight reads
    and B8 matrix stores with output boundary filters. A partial input-channel tile
    uses TLS weights with the same read interleave as MLS.
    With INT8 output, use_dsl_matrix_store writes through T.matrix_store,
    including boundary-filtered output tiles.
    Launch up to num_persistent_blocks CTAs and let each CTA traverse
    multiple output tiles with the same producer and consumer waves.
    For 1x1 convolution, k_stagger_groups rotates complete K pairs by the
    initial CTA M stripe. Each CTA reuses its offset on later output tiles.
    With group_oc_tiles_on_die, place the OC tiles of each M tile on one
    die when the launch alternates CTA IDs between dies and the grid
    holds a whole number of pairs of M tiles.
    """
    padding, OH, OW = _int8_geometry(N, H, W, IC, OC, kernel_size, stride, dilation, padding)
    M = N * OH * OW
    if block_M not in (128, 256) or block_N not in (128, 256) or block_K not in (64, 128, 256):
        raise ValueError("INT8 convolution WASP requires block_M=128/256, block_N=128/256 and block_K=64/128/256")
    if type(num_stages) is not int or num_stages not in (2, 4):
        raise ValueError("num_stages must be 2 or 4")
    if num_stages * (block_M + block_N) * block_K > 131072:
        raise ValueError("INT8 WASP LDS footprint exceeds 128 KiB")
    if type(num_persistent_blocks) is not int or num_persistent_blocks <= 0:
        raise ValueError("num_persistent_blocks must be a positive integer")
    if type(k_stagger_groups) is not int or k_stagger_groups < 0 or k_stagger_groups & (k_stagger_groups - 1):
        raise ValueError("k_stagger_groups must be 0 or a positive power of two")
    if k_stagger_groups and kernel_size != 1:
        raise ValueError("INT8 K staggering requires a 1x1 filter")
    if type(use_hytis) is not bool:
        raise ValueError("use_hytis must be a bool")
    threads = 768
    full_channel_tiles = IC // block_K
    has_channel_tail = IC % block_K != 0
    channel_tiles = full_channel_tiles + int(has_channel_tail)
    # MLS bypass_l1 (bps) requires every lane's global address to be 16-byte aligned.
    # With B_mls viewed as (OC, samples * IC), IC % 16 == 0 guarantees both row stride
    # (samples * IC) and per-sample offset (sample * IC) are 16B-aligned.
    # Hybrid MLS + tail TLS is restricted to 2-stage pipelines; 4-stage persistent
    # execution with mixed bypass_l1 MLS + L1-cached TLS triggers a TCP hitTest fault.
    use_mls_full_channels = (
        use_matrix_load_filter
        and full_channel_tiles > 0
        and IC % 16 == 0
        and (not has_channel_tail or num_stages == 2)
    )
    use_hybrid_weight_load = use_mls_full_channels and has_channel_tail
    use_matrix_load_filter = use_mls_full_channels and not has_channel_tail
    stagger_tiles = full_channel_tiles if use_hybrid_weight_load else channel_tiles
    channel_pairs = stagger_tiles // 2
    stagger_groups = min(k_stagger_groups, 1 << (channel_pairs.bit_length() - 1)) if k_stagger_groups and channel_pairs > 1 else 0
    samples = kernel_size * kernel_size
    steps = samples * channel_tiles
    m_blocks = tl.cdiv(M, block_M)
    n_blocks = tl.cdiv(OC, block_N)
    total_blocks = m_blocks * n_blocks
    hytis = _plan_int8_hytis_tail(
        total_blocks, num_persistent_blocks, block_M, block_N, use_hytis, num_stages, allow_m64=not use_dsl_matrix_store
    )
    if hytis is not None and hytis["lo_only"]:
        grid_size = hytis["n2_tiles"]
    else:
        grid_size = min(num_persistent_blocks, total_blocks)
    group_oc_tiles_on_die = (
        group_oc_tiles_on_die
        and not (hytis is not None and hytis["lo_only"])
        and n_blocks > 1
        and grid_size % (2 * n_blocks) == 0
    )
    if use_hytis and not group_oc_tiles_on_die and not (hytis is not None and hytis["lo_only"]):
        active_l1_tiles = hytis["n1_tiles"] if hytis is not None else total_blocks
        tile_layout_kind, tile_layout_gs = _select_adaptive_tile_layout(
            m_blocks, n_blocks, grid_size, block_M, block_N, active_l1_tiles
        )
    else:
        tile_layout_kind, tile_layout_gs = "row", 1
    fixed_n_tile = (tile_layout_kind == "row") and (total_blocks == grid_size or grid_size % n_blocks == 0)
    has_next_tile = (total_blocks > grid_size) or (hytis is not None and not hytis["lo_only"])

    half_M = block_M // 2
    check_m, check_n = M % block_M != 0, OC % block_N != 0
    store_args = f"{half_M}, {block_N}, {int(check_m)}, {int(check_n)}"
    dequant_store = f"int8_conv::dequant_store<{store_args}>"
    requant_store = f"int8_conv::requant_store<{store_args}>"
    channels_per_wave = block_N // 2
    if use_dsl_matrix_store and not requantize:
        raise ValueError("use_dsl_matrix_store requires INT8 output")
    parameters_per_lane = block_N // 32
    if use_dsl_matrix_store:
        # Keep the B8 store fragment on the same 2x2 wave partition as MMAC.
        store_atom = T.Fragment((32, 64), forward_fn=lambda i, j: (j // 4 + 16 * (i % 4), j % 4 + 4 * (i // 4)))
        store_layout = store_atom.repeat([half_M // 64, block_N // 128]).repeat([2, 2], True, False)
        if hytis is not None:
            l2_store_layout = store_atom.repeat([hytis["l2_half_m"] // 64, hytis["l2_block_n"] // 128]).repeat([2, 2], True, False)
        else:
            l2_store_layout = store_layout
    else:
        store_layout = None
        l2_store_layout = None
    if hytis is not None:
        l2_store_args = f"{hytis['l2_half_m']}, {hytis['l2_block_n']}, {int(check_m)}, {int(check_n)}"
        if hytis["l2_half_m"] == 32:
            l2_dequant_store = f"int8_conv::dequant_store_m32<{l2_store_args}>"
            l2_requant_store = f"int8_conv::requant_store_m32<{l2_store_args}>"
        else:
            l2_dequant_store = f"int8_conv::dequant_store<{l2_store_args}>"
            l2_requant_store = f"int8_conv::requant_store<{l2_store_args}>"
    else:
        l2_dequant_store = dequant_store
        l2_requant_store = requant_store

    stage_mask = num_stages - 1
    phase_shift = 1 if num_stages == 2 else 2
    period_mask = 2 * num_stages - 1
    # 4-stage unified barriers: 0..3 = stage_free (8 consumers), 4..7 = stage_ready (4 producers).
    stage_free, stage_ready = 0, 4
    # The LTS accumulator groups output columns by the B read interleave.
    b_read_alt = 4 if requantize else 2
    mmac_annotations = {"tl.hcu_mmac_lit": 0, "trans_c": 1}
    # The ready barriers track TLS completion through abarrier_seq.
    tls_annotations = {"no_implicit_async_commit_wait": 1}
    if use_mls_full_channels:
        # The transposed 32x64 B8 atom stays within the compact LDS plane.
        # The default 16x128 atom can introduce padding beyond 128 KiB.
        mls_annotations = {
            **tls_annotations,
            "tl.mls_resource_axis": -1,
            "tl.mls_lds_descriptor": tvm.get_global_func("tl.MakeMlsLdsDescriptor")(32, 64, True, 1, 8),
        }

    @T.macro
    def prefetch_parameters(WeightScale, Bias, scale_shard, bias_shard, n_start, cur_block_n):
        # The 2x2 wave partition assigns half of N to each pair of waves.
        cur_channels_per_wave = cur_block_n // 2
        cur_params_per_lane = cur_block_n // 32
        tx = T.get_thread_binding() % 256
        n_wave = n_start + tx // 128 * cur_channels_per_wave
        for j in T.unroll(cur_params_per_lane):
            oc = n_wave + j // b_read_alt * (16 * b_read_alt) + tx % 16 * b_read_alt + j % b_read_alt
            scale_shard[j] = T.if_then_else(oc < OC, WeightScale[oc], T.float32(0))
            bias_shard[j] = T.if_then_else(oc < OC, Bias[oc], T.float32(0))
        T.sched_barrier(0)

    @T.macro
    def requantize_value(value, scale_shard, bias_shard, combined_scale, output_inv_scale, j, cur_channels_per_wave):
        # The Alt4 accumulator and these parameter shards own the same OC.
        parameter_index = j % cur_channels_per_wave // 64 * 4 + j % 4
        scale = combined_scale * scale_shard[parameter_index]
        scaled_bias = bias_shard[parameter_index] * output_inv_scale
        scaled = T.call_pure_extern("float32", "fmaf", T.cast(value, "float32"), scale, scaled_bias)
        clamped = T.min(T.max(scaled, T.float32(0)), T.float32(127))
        rounded = T.call_pure_extern("float32", "nearbyintf", clamped)
        return T.cast(T.call_pure_extern("int32", "int8_conv::requant_to_int", rounded), "int8")

    @T.macro
    def write_epilogue(
        accum,
        ActivationScale,
        OutputInvScale,
        scale_shard,
        bias_shard,
        O,
        m_start,
        n_start,
        wave_base,
        cur_half_m,
        cur_block_n,
        cur_store_layout,
        cur_requant_store,
        cur_dequant_store,
        wait_params=True,
    ):
        if wait_params:
            T.s_waitcnt(0, "vmcnt")
        activation_scale = ActivationScale[0]
        if use_dsl_matrix_store:
            cur_channels_per_wave = cur_block_n // 2
            output_inv_scale = OutputInvScale[0]
            combined_scale = activation_scale * output_inv_scale
            quantized = T.alloc_fragment((cur_half_m, cur_block_n), "int8")
            store_fragment = T.alloc_fragment((cur_half_m, cur_block_n), "int8")
            T.annotate_layout({store_fragment: cur_store_layout})
            for i, j in T.Parallel(cur_half_m, cur_block_n):
                quantized[i, j] = requantize_value(
                    accum[i, j], scale_shard, bias_shard, combined_scale, output_inv_scale, j, cur_channels_per_wave
                )
            T.copy(quantized, store_fragment)
            T.matrix_store(store_fragment, O[m_start, n_start], boundary=(check_m, check_n))
        elif requantize:
            T.call_extern(
                cur_requant_store,
                accum.data,
                scale_shard.data,
                bias_shard.data,
                activation_scale,
                OutputInvScale[0],
                O.data,
                OC,
                M,
                m_start,
                n_start,
                wave_base,
                dtype="void",
            )
        else:
            T.call_extern(
                cur_dequant_store,
                accum.data,
                scale_shard.data,
                bias_shard.data,
                activation_scale,
                O.data,
                OC,
                M,
                m_start,
                n_start,
                wave_base,
                dtype="void",
            )

    @T.macro
    def load_input_raw(A, shared, m_start, channel, sample, slot, plane_stride=1):
        load_slot = T.call_pure_extern("int32", "conv_wasp::scoped_k_base", slot * plane_stride)
        T.img2col_load(
            A,
            shared[load_slot, :, :],
            output_coord=(m_start % OW, m_start // OW % OH, m_start // (OH * OW)),
            coffset=T.call_pure_extern("int32", "conv_wasp::scoped_k_base", channel * (block_K // 64)),
            filter_size=kernel_size,
            stride=stride,
            dilation=dilation,
            padding=padding,
            sample_idx=sample,
            annotations=tls_annotations,
        )

    @T.macro
    def load_weight_raw(B_mls, B_tls, shared, n_start, channel, sample, slot, plane_stride=1, use_mls=True):
        load_slot = T.call_pure_extern("int32", "conv_wasp::scoped_k_base", slot * plane_stride)
        if use_mls:
            k_start = T.call_pure_extern("int32", "conv_wasp::scoped_k_base", sample * IC + channel * block_K)
            T.matrix_load(
                B_mls[n_start, k_start],
                shared[load_slot, :, :],
                boundary=(None, False),
                bypass_l1=True,
                annotations=mls_annotations,
            )
        else:
            T.filter_load(
                B_tls,
                shared[load_slot, :, :],
                output_channel=n_start,
                coffset=T.call_pure_extern("int32", "conv_wasp::scoped_k_base", channel * (block_K // 64)),
                sample_idx=sample,
                annotations=tls_annotations,
            )

    @T.macro
    def issue_stage(
        A, B_mls, B_tls, a0_shared, a1_shared, b_shared, m_start, n_start, channel, sample, step, cur_half_m, stride_a=1, stride_b=1, use_mls=True
    ):
        slot = step & stage_mask
        phase = (step >> phase_shift) & 1
        if num_stages == 2:
            T.abarrier_try_wait(A_FREE_PING + 2 * slot, phase)
            T.abarrier_seq(A_READY_PING + 2 * slot)
            load_input_raw(A, a0_shared, m_start, channel, sample, slot, stride_a)
            T.abarrier_arrive(A_READY_PING + 2 * slot)

            T.abarrier_try_wait(B_FREE_PING + 2 * slot, phase)
            T.abarrier_seq(B_READY_PING + 2 * slot)
            load_weight_raw(B_mls, B_tls, b_shared, n_start, channel, sample, slot, stride_b, use_mls)
            T.abarrier_arrive(B_READY_PING + 2 * slot)

            T.abarrier_try_wait(A1_FREE_PING + 2 * slot, phase)
            T.abarrier_seq(A1_READY_PING + 2 * slot)
            load_input_raw(A, a1_shared, m_start + cur_half_m, channel, sample, slot, stride_a)
            T.abarrier_arrive(A1_READY_PING + 2 * slot)
        else:
            T.abarrier_try_wait(stage_free + slot, phase)
            T.abarrier_seq(stage_ready + slot)
            load_input_raw(A, a0_shared, m_start, channel, sample, slot, stride_a)
            load_weight_raw(B_mls, B_tls, b_shared, n_start, channel, sample, slot, stride_b, use_mls)
            load_input_raw(A, a1_shared, m_start + cur_half_m, channel, sample, slot, stride_a)
            T.abarrier_arrive(stage_ready + slot)
        T.sched_barrier(0)

    @T.macro
    def read_input(shared, fragment, slot, phase, free, ready, plane_stride=1):
        T.abarrier_try_wait(ready + 2 * slot, phase)
        T.ds_read_format(shared[slot * plane_stride, :, :], fragment)
        T.abarrier_arrive(free + 2 * slot)

    @T.macro
    def read_weight(shared, fragment, slot, phase, plane_stride=1):
        T.abarrier_try_wait(B_READY_PING + 2 * slot, phase)
        T.ds_read_format(shared[slot * plane_stride, :, :], fragment, alt=b_read_alt)
        T.abarrier_arrive(B_FREE_PING + 2 * slot)

    @T.macro
    def read_slot(a_shared, b_shared, a, b, slot, phase, free, ready, weight_first, stride_a=1, stride_b=1):
        if num_stages == 2:
            if weight_first:
                read_weight(b_shared, b, slot, phase, stride_b)
                read_input(a_shared, a, slot, phase, free, ready, stride_a)
            else:
                read_input(a_shared, a, slot, phase, free, ready, stride_a)
                read_weight(b_shared, b, slot, phase, stride_b)
        else:
            T.abarrier_try_wait(stage_ready + slot, phase)
            if weight_first:
                T.ds_read_format(b_shared[slot * stride_b, :, :], b, alt=b_read_alt)
                T.ds_read_format(a_shared[slot * stride_a, :, :], a)
            else:
                T.ds_read_format(a_shared[slot * stride_a, :, :], a)
                T.ds_read_format(b_shared[slot * stride_b, :, :], b, alt=b_read_alt)
            T.abarrier_arrive(stage_free + slot)

    @T.macro
    def release_slots(free):
        if num_stages == 2:
            T.abarrier_arrive(free)
            T.abarrier_arrive(free + 2)
            T.abarrier_arrive(B_FREE_PING)
            T.abarrier_arrive(B_FREE_PONG)
        else:
            T.abarrier_arrive(stage_free)
            T.abarrier_arrive(stage_free + 1)
            T.abarrier_arrive(stage_free + 2)
            T.abarrier_arrive(stage_free + 3)

    @T.macro
    def consume_pair(
        a_shared, b_shared, accum, a, b, free, ready, weight_first, ping_slot, ping_phase, pong_slot, pong_phase, clear, stride_a=1, stride_b=1
    ):
        read_slot(a_shared, b_shared, a, b, ping_slot, ping_phase, free, ready, weight_first, stride_a, stride_b)
        if weight_first:
            T.ebarrier_sync_cnt(CONSUMER_PING_EBAR_ID, 8)
            T.sched_barrier(0)
        else:
            T.ebarrier_arrive(CONSUMER_PING_EBAR_ID, 8)
            T.call_extern("tl::set_prio<1>", dtype="void")
        T.gemm(a, b, accum, clear_accum=clear, transpose_B=True, annotations=mmac_annotations)
        if weight_first:
            T.sched_barrier(0)
            T.ebarrier_arrive(CONSUMER_PONG_EBAR_ID, 8)
            T.sched_barrier(0)
        else:
            T.call_extern("tl::set_prio<0>", dtype="void")
        read_slot(a_shared, b_shared, a, b, pong_slot, pong_phase, free, ready, weight_first, stride_a, stride_b)
        if weight_first:
            T.call_extern("tl::set_prio<2>", dtype="void")
        else:
            T.ebarrier_sync_cnt(CONSUMER_PONG_EBAR_ID, 8)
            T.call_extern("tl::set_prio<3>", dtype="void")
        T.gemm(a, b, accum, transpose_B=True, annotations=mmac_annotations)
        T.call_extern("tl::set_prio<0>", dtype="void")

    @T.macro
    def consume(a_shared, b_shared, accum, a, b, free, ready, weight_first, k_base, stride_a=1, stride_b=1):
        if num_stages == 2:
            ping_slot = k_base & 1
            pong_slot = ping_slot ^ 1
            ping_phase = k_base >> 1
            pong_phase = (k_base + 1) >> 1
            if steps >= 2:
                # Use the first MMAC to initialize C at every persistent tile.
                consume_pair(
                    a_shared,
                    b_shared,
                    accum,
                    a,
                    b,
                    free,
                    ready,
                    weight_first,
                    ping_slot,
                    ping_phase & 1,
                    pong_slot,
                    pong_phase & 1,
                    True,
                    stride_a,
                    stride_b,
                )
            if steps >= 4:
                for pair in T.Serial(1, steps // 2, annotations={"tl.hcu_loop_unroll_disable": True}):
                    consume_pair(
                        a_shared,
                        b_shared,
                        accum,
                        a,
                        b,
                        free,
                        ready,
                        weight_first,
                        ping_slot,
                        (ping_phase + pair) & 1,
                        pong_slot,
                        (pong_phase + pair) & 1,
                        False,
                        stride_a,
                        stride_b,
                    )
            if steps % 2:
                read_slot(a_shared, b_shared, a, b, ping_slot, (ping_phase + steps // 2) & 1, free, ready, weight_first, stride_a, stride_b)
                # An unpaired tail has no PONG rendezvous before the next tile.
                if weight_first or has_next_tile:
                    T.ebarrier_sync_cnt(CONSUMER_PING_EBAR_ID, 8)
                else:
                    T.ebarrier_arrive(CONSUMER_PING_EBAR_ID, 8)
                T.gemm(a, b, accum, clear_accum=steps == 1, transpose_B=True, annotations=mmac_annotations)
        else:
            if steps >= 2:
                s0 = k_base
                s1 = k_base + 1
                consume_pair(
                    a_shared,
                    b_shared,
                    accum,
                    a,
                    b,
                    free,
                    ready,
                    weight_first,
                    s0 & stage_mask,
                    (s0 >> phase_shift) & 1,
                    s1 & stage_mask,
                    (s1 >> phase_shift) & 1,
                    True,
                    stride_a,
                    stride_b,
                )
            if steps >= 4:
                for pair in T.Serial(1, steps // 2, annotations={"tl.hcu_loop_unroll_disable": True}):
                    s0 = k_base + pair * 2
                    s1 = s0 + 1
                    consume_pair(
                        a_shared,
                        b_shared,
                        accum,
                        a,
                        b,
                        free,
                        ready,
                        weight_first,
                        s0 & stage_mask,
                        (s0 >> phase_shift) & 1,
                        s1 & stage_mask,
                        (s1 >> phase_shift) & 1,
                        False,
                        stride_a,
                        stride_b,
                    )
            if steps % 2:
                s_last = k_base + steps - 1
                read_slot(
                    a_shared,
                    b_shared,
                    a,
                    b,
                    s_last & stage_mask,
                    (s_last >> phase_shift) & 1,
                    free,
                    ready,
                    weight_first,
                    stride_a,
                    stride_b,
                )
                if weight_first or has_next_tile:
                    T.ebarrier_sync_cnt(CONSUMER_PING_EBAR_ID, 8)
                else:
                    T.ebarrier_arrive(CONSUMER_PING_EBAR_ID, 8)
                T.gemm(a, b, accum, clear_accum=steps == 1, transpose_B=True, annotations=mmac_annotations)
        T.sched_barrier(0)

    alloc_half_m = hytis["l2_half_m"] if (hytis is not None and hytis["lo_only"]) else half_M
    alloc_block_n = hytis["l2_block_n"] if (hytis is not None and hytis["lo_only"]) else block_N
    alloc_params_per_lane = alloc_block_n // 32

    @T.macro
    def consume_tiles(
        a_shared,
        b_shared,
        a_l2_shared,
        b_l2_shared,
        WeightScale,
        Bias,
        ActivationScale,
        OutputInvScale,
        O,
        block_id,
        block_count,
        free,
        ready,
        weight_first,
        wave_base,
    ):
        a = T.alloc_fragment((alloc_half_m, block_K), "int8")
        b = T.alloc_fragment((alloc_block_n, block_K), "int8")
        accum = T.alloc_fragment((alloc_half_m, alloc_block_n), "int32")
        scale_shard = T.alloc_local((alloc_params_per_lane,), "float32")
        bias_shard = T.alloc_local((alloc_params_per_lane,), "float32")
        release_slots(free)
        if hytis is not None:
            l2_hm = hytis["l2_half_m"]
            l2_bn = hytis["l2_block_n"]
            l2_stride_a = 1 if hytis["lo_only"] else (half_M // l2_hm)
            l2_stride_b = 1 if hytis["lo_only"] else (block_N // l2_bn)
            if not hytis["lo_only"]:
                if fixed_n_tile:
                    prefetch_parameters(WeightScale, Bias, scale_shard, bias_shard, block_id % n_blocks * block_N, block_N)
                for block_iter in T.Serial(hytis["n1_waves"]):
                    tile_id = block_id + block_iter * grid_size
                    tile_m, tile_n = _map_tile_id_tir(tile_id, m_blocks, n_blocks, tile_layout_kind, tile_layout_gs)
                    m_start = tile_m * block_M + (half_M if weight_first else 0)
                    n_start = tile_n * block_N
                    if not fixed_n_tile:
                        prefetch_parameters(WeightScale, Bias, scale_shard, bias_shard, n_start, block_N)
                    k_base = (block_iter * (steps & period_mask)) & period_mask
                    consume(a_shared, b_shared, accum, a, b, free, ready, weight_first, k_base)
                    T.call_extern("tl::set_prio<1>", dtype="void")
                    if fixed_n_tile:
                        if block_iter == 0:
                            T.s_waitcnt(0, "vmcnt")
                    write_epilogue(
                        accum,
                        ActivationScale,
                        OutputInvScale,
                        scale_shard,
                        bias_shard,
                        O,
                        m_start,
                        n_start,
                        wave_base,
                        half_M,
                        block_N,
                        store_layout,
                        requant_store,
                        dequant_store,
                        wait_params=not fixed_n_tile,
                    )
                    T.call_extern("tl::set_prio<0>", dtype="void")
            if hytis["lo_only"]:
                parent_id = block_id // hytis["factor"]
                parent_m, parent_n = _map_tile_id_tir(parent_id, m_blocks, n_blocks, tile_layout_kind, tile_layout_gs)
                sub_id = block_id % hytis["factor"]
                sub_m = sub_id // hytis["sub_n"]
                sub_n = sub_id % hytis["sub_n"]
                l2_m_start = parent_m * block_M + sub_m * hytis["l2_block_m"] + (l2_hm if weight_first else 0)
                l2_n_start = parent_n * block_N + sub_n * l2_bn
                prefetch_parameters(WeightScale, Bias, scale_shard, bias_shard, l2_n_start, l2_bn)
                consume(a_l2_shared, b_l2_shared, accum, a, b, free, ready, weight_first, 0, 1, 1)
                T.call_extern("tl::set_prio<1>", dtype="void")
                write_epilogue(
                    accum,
                    ActivationScale,
                    OutputInvScale,
                    scale_shard,
                    bias_shard,
                    O,
                    l2_m_start,
                    l2_n_start,
                    wave_base,
                    l2_hm,
                    l2_bn,
                    l2_store_layout,
                    l2_requant_store,
                    l2_dequant_store,
                )
                T.call_extern("tl::set_prio<0>", dtype="void")
            elif block_id < hytis["n2_tiles"]:
                a_l2 = T.alloc_fragment((l2_hm, block_K), "int8")
                b_l2 = T.alloc_fragment((l2_bn, block_K), "int8")
                accum_l2 = T.alloc_fragment((l2_hm, l2_bn), "int32")
                l2_scale_shard = T.alloc_local((l2_bn // 32,), "float32")
                l2_bias_shard = T.alloc_local((l2_bn // 32,), "float32")
                parent_id = hytis["n1_tiles"] + block_id // hytis["factor"]
                parent_m, parent_n = _map_tile_id_tir(parent_id, m_blocks, n_blocks, tile_layout_kind, tile_layout_gs)
                sub_id = block_id % hytis["factor"]
                sub_m = sub_id // hytis["sub_n"]
                sub_n = sub_id % hytis["sub_n"]
                l2_m_start = parent_m * block_M + sub_m * hytis["l2_block_m"] + (l2_hm if weight_first else 0)
                l2_n_start = parent_n * block_N + sub_n * l2_bn
                l2_k_base = (hytis["n1_waves"] * (steps & period_mask)) & period_mask
                prefetch_parameters(WeightScale, Bias, l2_scale_shard, l2_bias_shard, l2_n_start, l2_bn)
                consume(a_l2_shared, b_l2_shared, accum_l2, a_l2, b_l2, free, ready, weight_first, l2_k_base, l2_stride_a, l2_stride_b)
                T.call_extern("tl::set_prio<1>", dtype="void")
                write_epilogue(
                    accum_l2,
                    ActivationScale,
                    OutputInvScale,
                    l2_scale_shard,
                    l2_bias_shard,
                    O,
                    l2_m_start,
                    l2_n_start,
                    wave_base,
                    l2_hm,
                    l2_bn,
                    l2_store_layout,
                    l2_requant_store,
                    l2_dequant_store,
                )
                T.call_extern("tl::set_prio<0>", dtype="void")
        else:
            if fixed_n_tile:
                prefetch_parameters(WeightScale, Bias, scale_shard, bias_shard, block_id % n_blocks * block_N, block_N)
            for block_iter in T.Serial(block_count):
                tile_id = block_id + block_iter * grid_size
                tile_m, tile_n = _map_tile_id_tir(tile_id, m_blocks, n_blocks, tile_layout_kind, tile_layout_gs)
                m_start = tile_m * block_M + (half_M if weight_first else 0)
                n_start = tile_n * block_N
                if not fixed_n_tile:
                    prefetch_parameters(WeightScale, Bias, scale_shard, bias_shard, n_start, block_N)
                # Carry both the LDS slot and its phase across output tiles.
                k_base = (block_iter * (steps & period_mask)) & period_mask
                consume(a_shared, b_shared, accum, a, b, free, ready, weight_first, k_base)
                T.call_extern("tl::set_prio<1>", dtype="void")
                if fixed_n_tile:
                    if block_iter == 0:
                        T.s_waitcnt(0, "vmcnt")
                write_epilogue(
                    accum,
                    ActivationScale,
                    OutputInvScale,
                    scale_shard,
                    bias_shard,
                    O,
                    m_start,
                    n_start,
                    wave_base,
                    half_M,
                    block_N,
                    store_layout,
                    requant_store,
                    dequant_store,
                    wait_params=not fixed_n_tile,
                )
                T.call_extern("tl::set_prio<0>", dtype="void")

    @T.macro
    def produce_tile(A, B_mls, B_tls, a0_s, a1_s, b_s, m_start, n_start, k_base, block_id, cur_half_m, allow_stagger, stride_a=1, stride_b=1):
        if use_hybrid_weight_load:
            # Main complete channel slices stay strictly inside each filter tap -> fast MLS (L1 bypass).
            for channel in T.Serial(full_channel_tiles, annotations={"tl.hcu_loop_unroll_disable": True}):
                load_channel = channel
                if allow_stagger and stagger_groups > 1:
                    shifted = channel // 2 + block_id // n_blocks % stagger_groups
                    load_pair = T.if_then_else(shifted >= channel_pairs, shifted - channel_pairs, shifted)
                    load_channel = T.if_then_else(channel < channel_pairs * 2, load_pair * 2 + channel % 2, channel)
                for sample in T.unroll(samples):
                    issue_stage(
                        A,
                        B_mls,
                        B_tls,
                        a0_s,
                        a1_s,
                        b_s,
                        m_start,
                        n_start,
                        load_channel,
                        sample,
                        k_base + channel * samples + sample,
                        cur_half_m,
                        stride_a,
                        stride_b,
                        True,
                    )
            # Final partial channel slice uses TLS filter_load for per-tap zero padding.
            for sample in T.unroll(samples):
                issue_stage(
                    A,
                    B_mls,
                    B_tls,
                    a0_s,
                    a1_s,
                    b_s,
                    m_start,
                    n_start,
                    full_channel_tiles,
                    sample,
                    k_base + full_channel_tiles * samples + sample,
                    cur_half_m,
                    stride_a,
                    stride_b,
                    False,
                )
        elif allow_stagger and stagger_groups > 1 and channel_tiles % 2 == 0:
            k_offset = block_id // n_blocks % stagger_groups
            for pair in T.Serial(channel_pairs, annotations={"tl.hcu_loop_unroll_disable": True}):
                shifted = pair + k_offset
                load_pair = T.if_then_else(shifted >= channel_pairs, shifted - channel_pairs, shifted)
                for pair_step in T.unroll(2):
                    issue_stage(
                        A,
                        B_mls,
                        B_tls,
                        a0_s,
                        a1_s,
                        b_s,
                        m_start,
                        n_start,
                        load_pair * 2 + pair_step,
                        0,
                        k_base + pair * 2 + pair_step,
                        cur_half_m,
                        stride_a,
                        stride_b,
                        use_matrix_load_filter,
                    )
        else:
            for channel in T.Serial(channel_tiles, annotations={"tl.hcu_loop_unroll_disable": True}):
                load_channel = channel
                if allow_stagger and stagger_groups > 1:
                    # Retain the odd K tail in the same producer loop and descriptor state.
                    shifted = channel // 2 + block_id // n_blocks % stagger_groups
                    load_pair = T.if_then_else(shifted >= channel_pairs, shifted - channel_pairs, shifted)
                    load_channel = T.if_then_else(channel < channel_pairs * 2, load_pair * 2 + channel % 2, channel)
                # Keep sample immediates visible to the TLS lowering.
                for sample in T.unroll(samples):
                    issue_stage(
                        A,
                        B_mls,
                        B_tls,
                        a0_s,
                        a1_s,
                        b_s,
                        m_start,
                        n_start,
                        load_channel,
                        sample,
                        k_base + channel * samples + sample,
                        cur_half_m,
                        stride_a,
                        stride_b,
                        use_matrix_load_filter,
                    )

    @T.macro
    def run_wasp(A, B, ActivationScale, WeightScale, Bias, OutputInvScale, O):
        if use_mls_full_channels:
            B_mls = T.view(B, (OC, samples * IC))
        else:
            B_mls = B
        B_tls = B
        with T.Kernel(grid_size, threads=threads) as raw_block_id:
            # Raw ID parity selects the die. Give each die's consecutive
            # groups of n_blocks CTAs all OC tiles of one M tile.
            block_id = (
                (raw_block_id // (2 * n_blocks) * 2 + raw_block_id % 2) * n_blocks + raw_block_id // 2 % n_blocks
                if group_oc_tiles_on_die
                else raw_block_id
            )
            a0_shared = T.alloc_shared((num_stages, alloc_half_m, block_K), "int8")
            a1_shared = T.alloc_shared((num_stages, alloc_half_m, block_K), "int8")
            b_shared = T.alloc_shared((num_stages, alloc_block_n, block_K), "int8")
            if hytis is not None and not hytis["lo_only"]:
                a0_l2_shared = T.view(a0_shared, (num_stages * (half_M // hytis["l2_half_m"]), hytis["l2_half_m"], block_K))
                a1_l2_shared = T.view(a1_shared, (num_stages * (half_M // hytis["l2_half_m"]), hytis["l2_half_m"], block_K))
                b_l2_shared = T.view(b_shared, (num_stages * (block_N // hytis["l2_block_n"]), hytis["l2_block_n"], block_K))
            else:
                a0_l2_shared = a0_shared
                a1_l2_shared = a1_shared
                b_l2_shared = b_shared
            block_count = 1 if total_blocks == grid_size else T.ceildiv(total_blocks - block_id, grid_size)
            tx = T.get_thread_binding()

            if num_stages == 2:
                T.abarrier_init(A_FREE_PING, 4)
                T.abarrier_init(A_FREE_PONG, 4)
                T.abarrier_init(A1_FREE_PING, 4)
                T.abarrier_init(A1_FREE_PONG, 4)
                T.abarrier_init(B_FREE_PING, 8)
                T.abarrier_init(B_FREE_PONG, 8)
                T.abarrier_init(A_READY_PING, 4)
                T.abarrier_init(A_READY_PONG, 4)
                T.abarrier_init(A1_READY_PING, 4)
                T.abarrier_init(A1_READY_PONG, 4)
                T.abarrier_init(B_READY_PING, 4)
                T.abarrier_init(B_READY_PONG, 4)
            else:
                T.abarrier_init(stage_free, 8)
                T.abarrier_init(stage_free + 1, 8)
                T.abarrier_init(stage_free + 2, 8)
                T.abarrier_init(stage_free + 3, 8)
                T.abarrier_init(stage_ready, 4)
                T.abarrier_init(stage_ready + 1, 4)
                T.abarrier_init(stage_ready + 2, 4)
                T.abarrier_init(stage_ready + 3, 4)
            with T.attr(0, "pragma_import_c", CONV_WASP_SOURCE + INT8_STORE_SOURCE):
                T.ebarrier_sync_cnt(EBAR_ID, 12)

            if tx < 256:
                T.set_max_nreg(16, 0)
                if hytis is not None:
                    l2_hm = hytis["l2_half_m"]
                    l2_bn = hytis["l2_block_n"]
                    if not hytis["lo_only"]:
                        for block_iter in T.Serial(hytis["n1_waves"]):
                            tile_id = block_id + block_iter * grid_size
                            tile_m, tile_n = _map_tile_id_tir(tile_id, m_blocks, n_blocks, tile_layout_kind, tile_layout_gs)
                            k_base = (block_iter * (steps & period_mask)) & period_mask
                            produce_tile(
                                A, B_mls, B_tls, a0_shared, a1_shared, b_shared, tile_m * block_M, tile_n * block_N, k_base, block_id, half_M, True
                            )
                    if hytis["lo_only"]:
                        parent_id = block_id // hytis["factor"]
                        parent_m, parent_n = _map_tile_id_tir(parent_id, m_blocks, n_blocks, tile_layout_kind, tile_layout_gs)
                        sub_id = block_id % hytis["factor"]
                        sub_m = sub_id // hytis["sub_n"]
                        sub_n = sub_id % hytis["sub_n"]
                        l2_m_start = parent_m * block_M + sub_m * hytis["l2_block_m"]
                        l2_n_start = parent_n * block_N + sub_n * l2_bn
                        produce_tile(
                            A, B_mls, B_tls, a0_l2_shared, a1_l2_shared, b_l2_shared, l2_m_start, l2_n_start, 0, block_id, l2_hm, False, 1, 1
                        )
                    elif block_id < hytis["n2_tiles"]:
                        parent_id = hytis["n1_tiles"] + block_id // hytis["factor"]
                        parent_m, parent_n = _map_tile_id_tir(parent_id, m_blocks, n_blocks, tile_layout_kind, tile_layout_gs)
                        sub_id = block_id % hytis["factor"]
                        sub_m = sub_id // hytis["sub_n"]
                        sub_n = sub_id % hytis["sub_n"]
                        l2_m_start = parent_m * block_M + sub_m * hytis["l2_block_m"]
                        l2_n_start = parent_n * block_N + sub_n * l2_bn
                        l2_k_base = (hytis["n1_waves"] * (steps & period_mask)) & period_mask
                        produce_tile(
                            A,
                            B_mls,
                            B_tls,
                            a0_l2_shared,
                            a1_l2_shared,
                            b_l2_shared,
                            l2_m_start,
                            l2_n_start,
                            l2_k_base,
                            block_id,
                            l2_hm,
                            False,
                            half_M // l2_hm,
                            block_N // l2_bn,
                        )
                else:
                    for block_iter in T.Serial(block_count):
                        tile_id = block_id + block_iter * grid_size
                        tile_m, tile_n = _map_tile_id_tir(tile_id, m_blocks, n_blocks, tile_layout_kind, tile_layout_gs)
                        k_base = (block_iter * (steps & period_mask)) & period_mask
                        produce_tile(
                            A, B_mls, B_tls, a0_shared, a1_shared, b_shared, tile_m * block_M, tile_n * block_N, k_base, block_id, half_M, True
                        )
            elif tx < 512:
                T.set_max_nreg(244, 0)
                consume_tiles(
                    a0_shared,
                    b_shared,
                    a0_l2_shared,
                    b_l2_shared,
                    WeightScale,
                    Bias,
                    ActivationScale,
                    OutputInvScale,
                    O,
                    block_id,
                    block_count,
                    A_FREE_PING,
                    A_READY_PING,
                    False,
                    4,
                )
            else:
                T.set_max_nreg(244, 0)
                consume_tiles(
                    a1_shared,
                    b_shared,
                    a1_l2_shared,
                    b_l2_shared,
                    WeightScale,
                    Bias,
                    ActivationScale,
                    OutputInvScale,
                    O,
                    block_id,
                    block_count,
                    A1_FREE_PING,
                    A1_READY_PING,
                    True,
                    8,
                )

    if requantize:

        @T.prim_func
        def kernel_wasp_int8(
            A: T.Tensor((N, H, W, IC), "int8"),
            B: T.Tensor((OC, kernel_size, kernel_size, IC), "int8"),
            ActivationScale: T.Tensor((1,), "float32"),
            WeightScale: T.Tensor((OC,), "float32"),
            Bias: T.Tensor((OC,), "float32"),
            OutputInvScale: T.Tensor((1,), "float32"),
            O: T.Tensor((M, OC), "int8"),
        ):
            run_wasp(A, B, ActivationScale, WeightScale, Bias, OutputInvScale, O)

        return kernel_wasp_int8

    @T.prim_func
    def kernel_wasp(
        A: T.Tensor((N, H, W, IC), "int8"),
        B: T.Tensor((OC, kernel_size, kernel_size, IC), "int8"),
        ActivationScale: T.Tensor((1,), "float32"),
        WeightScale: T.Tensor((OC,), "float32"),
        Bias: T.Tensor((OC,), "float32"),
        O: T.Tensor((M, OC), "float16"),
    ):
        run_wasp(A, B, ActivationScale, WeightScale, Bias, ActivationScale, O)

    return kernel_wasp


@tl.jit(out_idx=[-1])
def conv_int8_stem_mmac_bias_relu(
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
    num_persistent_blocks: int = 48,
    requantize: bool = False,
    waves_per_m: int = 4,
):
    """Compile lightweight non-WASP BK=32 MMAC kernel for 3x3 IC=1 stem convolutions."""
    padding, OH, OW = _int8_geometry(N, H, W, IC, OC, kernel_size, stride, dilation, padding)
    if IC != 1 or kernel_size != 3 or dilation != 1:
        raise ValueError("INT8 stem_mmac kernel requires IC=1, kernel_size=3, and dilation=1")
    if type(num_persistent_blocks) is not int or num_persistent_blocks <= 0:
        raise ValueError("num_persistent_blocks must be a positive integer")
    if type(waves_per_m) is not int or waves_per_m not in (1, 2, 4):
        raise ValueError("waves_per_m must be 1, 2, or 4")
    oc_pad = tl.cdiv(OC, 16) * 16
    if 2 * oc_pad * 4 > 65536:
        raise ValueError("INT8 stem_mmac LDS scale/bias table exceeds 64 KiB")

    M = N * OH * OW
    m_tiles = tl.cdiv(M, 16)
    threads = 256
    grid_size = min(m_tiles, num_persistent_blocks * 8)
    fn_name = (
        f"int8_mmac_stem::conv3x3_ic1_mmac_bk32_kernel"
        f"<{N}, {H}, {W}, {OC}, {OH}, {OW}, {stride}, {padding}, "
        f"{threads}, {waves_per_m}, {str(bool(requantize)).lower()}>"
    )

    if requantize:

        @T.prim_func
        def kernel_stem_mmac_int8(
            A: T.Tensor((N, H, W, 1), "int8"),
            B: T.Tensor((OC, 3, 3, 1), "int8"),
            ActivationScale: T.Tensor((1,), "float32"),
            WeightScale: T.Tensor((OC,), "float32"),
            Bias: T.Tensor((OC,), "float32"),
            OutputInvScale: T.Tensor((1,), "float32"),
            O: T.Tensor((M, OC), "int8"),
        ):
            with T.Kernel(grid_size, threads=threads) as _bid:
                with T.attr(0, "pragma_import_c", INT8_STEM_MMAC_SOURCE):
                    T.call_extern(
                        fn_name,
                        A.data,
                        B.data,
                        ActivationScale.data,
                        WeightScale.data,
                        Bias.data,
                        OutputInvScale.data,
                        O.data,
                        grid_size,
                        dtype="void",
                    )

        return kernel_stem_mmac_int8

    @T.prim_func
    def kernel_stem_mmac_fp16(
        A: T.Tensor((N, H, W, 1), "int8"),
        B: T.Tensor((OC, 3, 3, 1), "int8"),
        ActivationScale: T.Tensor((1,), "float32"),
        WeightScale: T.Tensor((OC,), "float32"),
        Bias: T.Tensor((OC,), "float32"),
        O: T.Tensor((M, OC), "float16"),
    ):
        with T.Kernel(grid_size, threads=threads) as _bid:
            with T.attr(0, "pragma_import_c", INT8_STEM_MMAC_SOURCE):
                T.call_extern(
                    fn_name,
                    A.data,
                    B.data,
                    ActivationScale.data,
                    WeightScale.data,
                    Bias.data,
                    ActivationScale.data,
                    O.data,
                    grid_size,
                    dtype="void",
                )

    return kernel_stem_mmac_fp16


def conv2d_int8_bias_relu(*args, **kwargs):
    """Compatibility entry point for the cached PyTorch INT8 API."""
    from perf.convolution.conv_int8_api import conv2d_int8_bias_relu as run

    return run(*args, **kwargs)
