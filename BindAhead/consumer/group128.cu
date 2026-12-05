/*
 * Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <algorithm>
#include <type_traits>
#include <cstdint>
template<class T> __device__ __forceinline__ T div_up(T a,T b){return (a+b-1)/b;}
template <typename T>
__forceinline__ __device__ T find_max_elem_in_warp(T value) {
  for (int offset = 16; offset > 0; offset /= 2) {
    value = T(std::max(float(value), __shfl_down_sync(0xFFFFFFFF, float(value), offset)));
  }
  value = T(__shfl_sync(0xffffffff, float(value), 0));
  return value;
}


using InputType=__nv_bfloat16;using OutputType=__nv_fp8_e4m3;using ScaleType=float;
__device__ __forceinline__ void scale_1x128_kernel_bindahead_body(OutputType* output, ScaleType* scales,
                                   InputType const* const input, int dim_x, int dim_y) {
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890))
  uint32_t scales_along_dim_x = div_up(dim_x, 128);
  size_t scales_along_dim_y = div_up(dim_y, 1);
  size_t stride_scale_dim_y = div_up(dim_y, 4) * 4;
  using Input2Type =
      typename std::conditional<std::is_same<InputType, half>::value, half2, __nv_bfloat162>::type;
  for (uint32_t warp_idx = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
       warp_idx < scales_along_dim_x * scales_along_dim_y;
       warp_idx += gridDim.x * blockDim.x / 32) {
    int scales_idx_y = warp_idx / scales_along_dim_x;
    int scales_idx_x = warp_idx % scales_along_dim_x;

    InputType const* input_line = input + (size_t)scales_idx_y * dim_x + scales_idx_x * 128;
    InputType input_amax = InputType(0);
    // Each thread reads 2 elements from input_line
    int lane_id = threadIdx.x % 32 * 2;

    Input2Type input_frag2[2] = {Input2Type(0, 0), Input2Type(0, 0)};
#pragma unroll
    for (int i = 0; i < 2; i++) {
      input_frag2[i] = *((Input2Type*)(input_line) + lane_id / 2);
      input_line += 64;
    }
#pragma unroll
    for (int i = 0; i < 2; i++) {
      input_amax = InputType(
            __hmax(input_amax, __hmax(__habs(input_frag2[i].x), __habs(input_frag2[i].y))));
    }

    unsigned raw = __bfloat16_as_ushort(input_amax);
    unsigned key = raw < 0x80u ? 0u : raw;
    unsigned max_key = __reduce_max_sync(0xffffffffu, key);
    unsigned first_raw = __shfl_sync(0xffffffffu, raw, 0);
    InputType amax = __ushort_as_bfloat16((unsigned short)(max_key ? max_key : first_raw));
    ScaleType scale = amax != InputType(0.f) ? 448.f / ScaleType(amax) : 1.f;

    if (lane_id == 0) {
      scales[(size_t)scales_idx_x * stride_scale_dim_y + scales_idx_y] = ScaleType(1.f / scale);
    }

    OutputType* output_line = output + (size_t)scales_idx_y * dim_x + scales_idx_x * 128;
#pragma unroll
    for (int i = 0; i < 2; i++) {
      ScaleType value_1 = ScaleType(input_frag2[i].x) * scale;
        ScaleType value_2 = ScaleType(input_frag2[i].y) * scale;
        __nv_fp8x2_e4m3 packed(make_float2(value_1, value_2));
        *reinterpret_cast<__nv_fp8x2_e4m3*>(output_line + lane_id) = packed;
      output_line += 64;
    }
  }
#endif
}
extern "C" __global__ void bindahead_provider(OutputType* output, ScaleType* scales, InputType const* const input, int dim_x, int dim_y) {
scale_1x128_kernel_bindahead_body(output, scales, input, dim_x, dim_y);
}
