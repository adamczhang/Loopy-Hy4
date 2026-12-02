// r4d_valres.hip -- value-residual FP32 lerp kernel for Ricursive models.
//
// Computes:
//   blend = 1.0f / (1.0f + expf(-float(lambda[0])))
//   out[m, i] = bf16(float(valres[m, i]) + blend * (float(normed[m, i]) - float(valres[m, i])))
// in FP32 (compiled with -ffp-contract=off) and rounds to bf16 RTNE.
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstring>

#include "r4d_plugin.h"
#include "r4d_common.h"
#include "r4d_launch.h"
#include "r4d_chain.h"

namespace {

constexpr uint32_t kValresThreads = 256;

__device__ __forceinline__ float load_lambda(const void* lam, uint32_t lam_dt) {
    return (lam_dt == RAD_F32)
        ? ((const float*)lam)[0]
        : bf16_to_f32(((const uint16_t*)lam)[0]);
}

__device__ __forceinline__ uint16_t bf16_rtne_quiet(float f) {
    const uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x40u);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

__device__ __forceinline__ void valres_lerp_body(
    const uint16_t* __restrict__ vr, long long vr_ld,
    const uint16_t* __restrict__ nm, long long nm_ld,
    const void*     __restrict__ lam, uint32_t lam_dt,
    uint16_t*       __restrict__ out, long long o_ld,
    uint32_t hidden)
{
    const uint32_t m = blockIdx.x;
    const float lv = load_lambda(lam, lam_dt);
    const float blend = 1.0f / (1.0f + expf(-lv));
    const uint16_t* __restrict__ vr_row = vr + (size_t)m * (size_t)vr_ld;
    const uint16_t* __restrict__ nm_row = nm + (size_t)m * (size_t)nm_ld;
    uint16_t*       __restrict__ o_row  = out + (size_t)m * (size_t)o_ld;

    for (uint32_t i = threadIdx.x; i < hidden; i += kValresThreads) {
        const float a = bf16_to_f32(vr_row[i]);
        const float b = bf16_to_f32(nm_row[i]);
        o_row[i] = bf16_rtne_quiet(a + blend * (b - a));
    }
}

__device__ __forceinline__ void valres_lerp_vec8_body(
    const uint16_t* __restrict__ vr, long long vr_ld,
    const uint16_t* __restrict__ nm, long long nm_ld,
    const void*     __restrict__ lam, uint32_t lam_dt,
    uint16_t*       __restrict__ out, long long o_ld,
    uint32_t hidden8)
{
    const uint32_t m = blockIdx.x;
    const float lv = load_lambda(lam, lam_dt);
    const float blend = 1.0f / (1.0f + expf(-lv));
    const r4d_u32x4* __restrict__ vr_row = (const r4d_u32x4*)(vr + (size_t)m * (size_t)vr_ld);
    const r4d_u32x4* __restrict__ nm_row = (const r4d_u32x4*)(nm + (size_t)m * (size_t)nm_ld);
    r4d_u32x4*       __restrict__ o_row  = (r4d_u32x4*)(out + (size_t)m * (size_t)o_ld);

    for (uint32_t i = threadIdx.x; i < hidden8; i += kValresThreads) {
        const r4d_u32x4 va = vr_row[i];
        const r4d_u32x4 vb = nm_row[i];
        r4d_u32x4 vo;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float a0 = bf16w_lo(va[k]);
            const float a1 = bf16w_hi(va[k]);
            const float b0 = bf16w_lo(vb[k]);
            const float b1 = bf16w_hi(vb[k]);
            vo[k] = bf16x2_rne_nan(a0 + blend * (b0 - a0), a1 + blend * (b1 - a1));
        }
        o_row[i] = vo;
    }
}

__global__ __launch_bounds__(kValresThreads) void valres_lerp_kernel(
    const uint16_t* __restrict__ vr, long long vr_ld,
    const uint16_t* __restrict__ nm, long long nm_ld,
    const void*     __restrict__ lam, uint32_t lam_dt,
    uint16_t*       __restrict__ out, long long o_ld,
    uint32_t hidden)
{
    valres_lerp_body(vr, vr_ld, nm, nm_ld, lam, lam_dt, out, o_ld, hidden);
}

__global__ __launch_bounds__(kValresThreads) void r4dchain_valres_lerp(
    const uint16_t* __restrict__ vr, long long vr_ld,
    const uint16_t* __restrict__ nm, long long nm_ld,
    const void*     __restrict__ lam, uint32_t lam_dt,
    uint16_t*       __restrict__ out, long long o_ld,
    uint32_t hidden)
{
    r4d_chain_wait();
    valres_lerp_body(vr, vr_ld, nm, nm_ld, lam, lam_dt, out, o_ld, hidden);
    r4d_chain_done();
}

__global__ __launch_bounds__(kValresThreads) void valres_lerp_vec8_kernel(
    const uint16_t* __restrict__ vr, long long vr_ld,
    const uint16_t* __restrict__ nm, long long nm_ld,
    const void*     __restrict__ lam, uint32_t lam_dt,
    uint16_t*       __restrict__ out, long long o_ld,
    uint32_t hidden8)
{
    valres_lerp_vec8_body(vr, vr_ld, nm, nm_ld, lam, lam_dt, out, o_ld, hidden8);
}

__global__ __launch_bounds__(kValresThreads) void r4dchain_valres_lerp_vec8(
    const uint16_t* __restrict__ vr, long long vr_ld,
    const uint16_t* __restrict__ nm, long long nm_ld,
    const void*     __restrict__ lam, uint32_t lam_dt,
    uint16_t*       __restrict__ out, long long o_ld,
    uint32_t hidden8)
{
    r4d_chain_wait();
    valres_lerp_vec8_body(vr, vr_ld, nm, nm_ld, lam, lam_dt, out, o_ld, hidden8);
    r4d_chain_done();
}

}  /* namespace */

enum { VR_VALRES = 0, VR_NORMED, VR_LAMBDA, VR_OUT };

extern "C" int r4d_rad_valres_lerp(const RadArgs* a, RadStream s) {
    if (!a) return R4D_NO(RAD_E_INVAL);
    const char* dtype = r4d_gets(a, "dtype");
    if (dtype && std::strcmp(dtype, "bf16") != 0) return R4D_NO(RAD_E_DTYPE);

    const RadTensor* vr  = r4d_opt(a, VR_VALRES);
    const RadTensor* nm  = r4d_opt(a, VR_NORMED);
    const RadTensor* lam = r4d_opt(a, VR_LAMBDA);
    const RadTensor* out = r4d_opt(a, VR_OUT);
    if (!vr || !nm || !lam || !out) return R4D_NO(RAD_E_INVAL);

    if (vr->dtype != RAD_BF16 || nm->dtype != RAD_BF16 || out->dtype != RAD_BF16)
        return R4D_NO(RAD_E_DTYPE);
    if (lam->dtype != RAD_BF16 && lam->dtype != RAD_F32)
        return R4D_NO(RAD_E_DTYPE);
    if (r4d_numel(lam) < 1) return R4D_NO(RAD_E_SHAPE);
    if (out->rank < 1) return R4D_NO(RAD_E_SHAPE);

    const long long hidden = r4d_geti_or(a, "hidden", r4d_dim(out, (int)out->rank - 1));
    if (hidden <= 0 || hidden > 0x7fffffffLL) return R4D_NO(RAD_E_SHAPE);

    long long M_vr = 0, M_nm = 0, M_o = 0;
    const long long vr_ld = r4d_rows_pitch(vr, hidden, &M_vr);
    const long long nm_ld = r4d_rows_pitch(nm, hidden, &M_nm);
    const long long o_ld  = r4d_rows_pitch(out, hidden, &M_o);
    if (vr_ld < hidden || nm_ld < hidden || o_ld < hidden) return R4D_NO(RAD_E_STRIDE);
    if (M_o < 0 || M_vr < M_o || M_nm < M_o) return R4D_NO(RAD_E_SHAPE);
    if (M_o > 0x7fffffffLL) return R4D_NO(RAD_E_SHAPE);
    if (M_o == 0) return RAD_OK;

    const bool chain = r4d_geti_or(a, "chain", 0) != 0 && M_o <= 64;
    const bool vec8 = (hidden % 8 == 0) &&
                      r4d_aligned(vr->data, 16) && r4d_aligned(nm->data, 16) &&
                      r4d_aligned(out->data, 16) &&
                      (vr_ld % 8 == 0) && (nm_ld % 8 == 0) && (o_ld % 8 == 0);
    if (vec8) {
        if (chain) {
            R4D_KLAUNCH(r4dchain_valres_lerp_vec8,
                        dim3((uint32_t)M_o), dim3(kValresThreads), (hipStream_t)s,
                        (const uint16_t*)vr->data, vr_ld,
                        (const uint16_t*)nm->data, nm_ld,
                        lam->data, lam->dtype,
                        (uint16_t*)out->data, o_ld,
                        (uint32_t)(hidden / 8));
        } else {
            R4D_KLAUNCH(valres_lerp_vec8_kernel,
                        dim3((uint32_t)M_o), dim3(kValresThreads), (hipStream_t)s,
                        (const uint16_t*)vr->data, vr_ld,
                        (const uint16_t*)nm->data, nm_ld,
                        lam->data, lam->dtype,
                        (uint16_t*)out->data, o_ld,
                        (uint32_t)(hidden / 8));
        }
    } else {
        if (chain) {
            R4D_KLAUNCH(r4dchain_valres_lerp,
                        dim3((uint32_t)M_o), dim3(kValresThreads), (hipStream_t)s,
                        (const uint16_t*)vr->data, vr_ld,
                        (const uint16_t*)nm->data, nm_ld,
                        lam->data, lam->dtype,
                        (uint16_t*)out->data, o_ld,
                        (uint32_t)hidden);
        } else {
            R4D_KLAUNCH(valres_lerp_kernel,
                        dim3((uint32_t)M_o), dim3(kValresThreads), (hipStream_t)s,
                        (const uint16_t*)vr->data, vr_ld,
                        (const uint16_t*)nm->data, nm_ld,
                        lam->data, lam->dtype,
                        (uint16_t*)out->data, o_ld,
                        (uint32_t)hidden);
        }
    }
    return hipGetLastError() == hipSuccess ? RAD_OK : R4D_NO(RAD_E_DEVICE);
}
