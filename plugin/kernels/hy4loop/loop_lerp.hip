#include "loop_lerp.h"

#include <hip/hip_runtime.h>

namespace {

constexpr uint32_t threads = 256;

// Elementwise layout, BF16 conversions and launch pattern from Qwen's loop_scale_cols.
__device__ __forceinline__ float bf2f(uint16_t h) { return __uint_as_float((uint32_t)h << 16); }
__device__ __forceinline__ uint16_t f2bf(float f) {
    const uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x0040u);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

__global__ __launch_bounds__(256) void lerp(LoopLerpCall c) {
    const int64_t col = (int64_t)blockIdx.x * threads + threadIdx.x;
    if (col >= c.cols) return;
    const int64_t row = blockIdx.y;
    const uint16_t x = c.input[row * c.input_stride + col];
    const uint16_t y = c.block[row * c.block_stride + col];
    const float x32 = bf2f(x), y32 = bf2f(y);
    c.output[row * c.output_stride + col] =
        c.lambda == 0 ? x : c.lambda == 1 ? y : f2bf(x32 + c.lambda * (y32 - x32));
}

} // namespace

int loop_lerp_device(const RadArgs* args, RadStream stream) {
    LoopLerpCall c{};
    const int rc = loop_lerp_args(args, c);
    if (rc != RAD_OK) return rc;
    if (c.rows > 65535 || c.cols > 0x7fffffff) return RAD_E_SHAPE;
    void* params[] = { &c };
    const dim3 grid((uint32_t)((c.cols + threads - 1) / threads), (uint32_t)c.rows);
    return hipLaunchKernel((const void*)lerp, grid, dim3(threads), params, 0,
                           (hipStream_t)stream) == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}
