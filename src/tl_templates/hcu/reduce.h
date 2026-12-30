#pragma once

#include <tl_templates/hcu/common.h>
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx92a__) ||                 \
    defined(__gfx946__) || defined(__gfx948__)
#include <tl_templates/hcu/barrier.h>
#endif

namespace tl {

struct SumOp {
  template <typename T> TL_DEVICE T operator()(T const &x, T const &y) {
    return x + y;
  }
};

struct SumOp_f32x2 {
  TL_DEVICE float2 operator()(float2 const &x, float2 const &y) {
    return tl::add2(x, y);
  }
};

struct MaxOp_f32x2 {
  TL_DEVICE float2 operator()(float2 const &x, float2 const &y) {
    return tl::max2(x, y);
  }
};

struct MinOp_f32x2 {
  TL_DEVICE float2 operator()(float2 const &x, float2 const &y) {
    return tl::min2(x, y);
  }
};

template <int Mask>
static __device__ __forceinline__ float2 permlane_sum_pair_f32(float2 v) {
#if __has_builtin(__builtin_hcu_permlane16_swap_b32) && \
    __has_builtin(__builtin_hcu_permlane32_swap_b32)
  if constexpr (Mask == 16 || Mask == 32) {
    unsigned int bx, by;
    __builtin_memcpy(&bx, &v.x, sizeof(bx));
    __builtin_memcpy(&by, &v.y, sizeof(by));
    auto px = Mask == 16
                  ? __builtin_hcu_permlane16_swap_b32(bx, bx, false, false)
                  : __builtin_hcu_permlane32_swap_b32(bx, bx, false, false);
    auto py = Mask == 16
                  ? __builtin_hcu_permlane16_swap_b32(by, by, false, false)
                  : __builtin_hcu_permlane32_swap_b32(by, by, false, false);
    unsigned int px0 = px[0], px1 = px[1];
    unsigned int py0 = py[0], py1 = py[1];
    float x0, x1, y0, y1;
    __builtin_memcpy(&x0, &px0, sizeof(x0));
    __builtin_memcpy(&x1, &px1, sizeof(x1));
    __builtin_memcpy(&y0, &py0, sizeof(y0));
    __builtin_memcpy(&y1, &py1, sizeof(y1));
    // Addition is commutative: {p[0], p[1]} holds {self, peer} on every lane.
    return tl::add2(make_float2(x0, y0), make_float2(x1, y1));
  }
#endif
  float2 peer =
      make_float2(tl::shfl_xor<Mask>(v.x), tl::shfl_xor<Mask>(v.y));
  return tl::add2(v, peer);
}

struct MaxOp {
  template <typename T> TL_DEVICE T operator()(T const &x, T const &y) {
    return tl::max(x, y);
  }
};

struct MinOp {
  template <typename T> TL_DEVICE T operator()(T const &x, T const &y) {
    return tl::min(x, y);
  }
};

struct BitAndOp {
  template <typename T> TL_DEVICE T operator()(T const &x, T const &y) {
    return x & y;
  }
};

struct BitOrOp {
  template <typename T> TL_DEVICE T operator()(T const &x, T const &y) {
    return x | y;
  }
};

struct BitXorOp {
  template <typename T> TL_DEVICE T operator()(T const &x, T const &y) {
    return x ^ y;
  }
};

template <class Reducer, int Threads, bool UseAbs, bool NeedAccumulate>
struct SharedReduceWarp {
  template <typename T>
  static TL_DEVICE void run(const T *__restrict__ src, T *__restrict__ dst,
                            int total_dest, int reduce_extent, int tail,
                            T init_value) {
    if (total_dest <= 0 || reduce_extent <= 0)
      return;
    constexpr int kWarpSize = 64;
    static_assert(Threads % kWarpSize == 0,
                  "SharedReduceWarp expects blockDim.x to be a multiple of "
                  "wave size on HCU.");
    const int tid = threadIdx.x;
    const int warp_id = tid / kWarpSize;
    const int lane = tid % kWarpSize;
    const int num_warps = Threads / kWarpSize;

    for (int dest_idx = warp_id; dest_idx < total_dest; dest_idx += num_warps) {
      const int prefix = tail == 1 ? dest_idx : dest_idx / tail;
      const int suffix = tail == 1 ? 0 : dest_idx % tail;
      const int src_base = (prefix * reduce_extent) * tail + suffix;
      const int dst_index = prefix * tail + suffix;

      T partial = init_value;
      for (int rv = lane; rv < reduce_extent; rv += kWarpSize) {
        T val = src[src_base + rv * tail];
        if constexpr (UseAbs) {
          val = val < T(0) ? -val : val;
        }
        partial = Reducer()(partial, val);
      }

      for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
        T other = __shfl_down(partial, offset, kWarpSize);
        partial = Reducer()(partial, other);
      }

      if (lane == 0) {
        if constexpr (NeedAccumulate) {
          partial = Reducer()(dst[dst_index], partial);
        }
        dst[dst_index] = partial;
      }
    }
  }
};

struct SyncThreadsBarrier {
  template <int phase = 0> static TL_DEVICE void sync() { __syncthreads(); }
};

#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx92a__) ||                 \
    defined(__gfx946__) || defined(__gfx948__)
// HCU partial barrier policy. The compiler allocates BarrierId from the exact
// participating thread range before this template is instantiated.
template <int BarrierId, int WaveCount> struct EBarrier {
  static_assert(BarrierId >= 0 && BarrierId < 16,
                "EBarrier ID must be in [0, 15]");
  static_assert(WaveCount > 0, "EBarrier wave count must be positive");
  static TL_DEVICE void sync() { tl::ebarrier_sync_cnt(BarrierId, WaveCount); }
};
#endif

template <class Reducer, int threads, int scale, int thread_offset = 0,
          class Barrier = SyncThreadsBarrier, int batch_size = 1,
          int workspace_stride = 0>
struct AllReduce {
  static_assert(threads == 1024 || threads == 512 || threads == 256 ||
                threads == 128 || threads == 64 || threads == 32 ||
                threads == 16 || threads == 8 || threads == 4 || threads == 2);
  static_assert(threads % scale == 0);

  template <typename T> static __device__ T run(T x, T *red_buf = nullptr) {
    constexpr int offset = threads / 2;
    constexpr int warpSize = 64;

    if constexpr (offset >= warpSize) {
      Barrier::sync();
      red_buf[threadIdx.x - thread_offset] = x;
      Barrier::sync();
      x = Reducer()(x, red_buf[(threadIdx.x - thread_offset) ^ offset]);
    } else if constexpr (std::is_same<Reducer, SumOp_f32x2>::value &&
                         std::is_same<T, float2>::value) {
      x = permlane_sum_pair_f32<offset>(x);
    } else {
      x = Reducer()(x, tl::shfl_xor<offset>(x));
    }
    if constexpr (offset == scale) {
      return x;
    } else {
      return AllReduce<Reducer, offset, scale, thread_offset, Barrier>::run(
          x, red_buf);
    }
  }

  template <typename T>
  static TL_DEVICE void run_batch(T *x, T *red_buf = nullptr) {
    constexpr int offset = threads / 2;
    constexpr int warpSize = 64;

    if constexpr (offset >= warpSize) {
      Barrier::sync();
#pragma unroll
      for (int i = 0; i < batch_size; ++i) {
        red_buf[(threadIdx.x - thread_offset) + i * workspace_stride] = x[i];
      }
      Barrier::sync();
#pragma unroll
      for (int i = 0; i < batch_size; ++i) {
        x[i] =
            Reducer()(x[i], red_buf[((threadIdx.x - thread_offset) ^ offset) +
                                    i * workspace_stride]);
      }
    } else {
#pragma unroll
      for (int i = 0; i < batch_size; ++i) {
        if constexpr (std::is_same<Reducer, SumOp_f32x2>::value &&
                      std::is_same<T, float2>::value) {
          x[i] = permlane_sum_pair_f32<offset>(x[i]);
        } else {
          x[i] = Reducer()(x[i], tl::shfl_xor<offset>(x[i]));
        }
      }
    }
    if constexpr (offset != scale) {
      AllReduce<Reducer, offset, scale, thread_offset, Barrier, batch_size,
                workspace_stride>::run_batch(x, red_buf);
    }
  }
};

template <typename T, typename ReduceOp>
TL_DEVICE T warp_reduce(T value, ReduceOp op) {
  value = op(value, tl::shfl_xor<32>(value));
  value = op(value, tl::shfl_xor<16>(value));
  value = op(value, tl::shfl_xor<8>(value));
  value = op(value, tl::shfl_xor<4>(value));
  value = op(value, tl::shfl_xor<2>(value));
  value = op(value, tl::shfl_xor<1>(value));
  return value;
}

template <typename T> TL_DEVICE T warp_reduce_sum(T value) {
  return warp_reduce<T>(value, SumOp());
}

template <typename T> TL_DEVICE T warp_reduce_max(T value) {
  return warp_reduce<T>(value, MaxOp());
}

template <typename T> TL_DEVICE T warp_reduce_min(T value) {
  return warp_reduce<T>(value, MinOp());
}

template <typename T> TL_DEVICE T warp_reduce_bitand(T value) {
  return warp_reduce<T>(value, BitAndOp());
}

template <typename T> TL_DEVICE T warp_reduce_bitor(T value) {
  return warp_reduce<T>(value, BitOrOp());
}

} // namespace tl
