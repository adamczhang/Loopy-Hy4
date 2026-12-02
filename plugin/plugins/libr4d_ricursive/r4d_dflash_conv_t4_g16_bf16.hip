// DFlash2 4-tap grouped dynamic depthwise convolution, fused (taps=4, group_size=16, bf16).
//
// Device math is in r4d_dflash_conv_body.h.
#include <hip/hip_runtime.h>
#include <cstring>
#include "r4d_gdn_args.h"
#include "r4d_dflash_conv_body.h"
#include "r4d_chain.h"

#define DFC_THREADS 128
#define DFC_VEC     8

template <int TAPS, int GROUP>
__global__ __launch_bounds__(DFC_THREADS) void r4d_dflash_conv_kernel(
    const r4d_u16* __restrict__ x, const r4d_u16* __restrict__ delta,
    const r4d_u16* __restrict__ base, r4d_u16* __restrict__ out,
    int H, int dpitch, int NG, int vpr, int blockmask)
{
    const int hv = blockIdx.x * DFC_THREADS + threadIdx.x;
    r4d_dflash_conv_body<TAPS, GROUP>(x, delta, base, out, H, dpitch, NG, vpr,
                                      blockmask, blockIdx.y, hv);
}

template <int TAPS, int GROUP>
__global__ __launch_bounds__(DFC_THREADS) void r4dchain_dflash_conv(
    const r4d_u16* __restrict__ x, const r4d_u16* __restrict__ delta,
    const r4d_u16* __restrict__ base, r4d_u16* __restrict__ out,
    int H, int dpitch, int NG, int vpr, int blockmask)
{
    r4d_chain_wait();
    const int hv = blockIdx.x * DFC_THREADS + threadIdx.x;
    r4d_dflash_conv_body<TAPS, GROUP>(x, delta, base, out, H, dpitch, NG, vpr,
                                      blockmask, blockIdx.y, hv);
    r4d_chain_done();
}

static int dflash_conv_t4_launch(const void* x, const void* delta, const void* base, void* out,
                                 int T, int H, int dpitch, int NG, int taps, int group,
                                 int block_size, void* stream, bool chain)
{
    if (taps != 4 || group != 16) return -1;
    if (H <= 0 || H % (group * DFC_VEC) || NG != H / group) return -1;
    if (block_size < 1 || (block_size & (block_size - 1))) return -1;
    if (T <= 0) return 0;

    const int vpr = H / DFC_VEC;
    dim3 grid((vpr + DFC_THREADS - 1) / DFC_THREADS, T), blk(DFC_THREADS);
    if (chain) {
        hipLaunchKernelGGL((r4dchain_dflash_conv<4, 16>),
                           grid, blk, 0, (hipStream_t)stream,
                           (const r4d_u16*)x, (const r4d_u16*)delta, (const r4d_u16*)base,
                           (r4d_u16*)out, H, dpitch, NG, vpr, block_size - 1);
    } else {
        hipLaunchKernelGGL((r4d_dflash_conv_kernel<4, 16>),
                           grid, blk, 0, (hipStream_t)stream,
                           (const r4d_u16*)x, (const r4d_u16*)delta, (const r4d_u16*)base,
                           (r4d_u16*)out, H, dpitch, NG, vpr, block_size - 1);
    }
    return (int)hipGetLastError();
}

enum { DC_X = 0, DC_DELTA, DC_BASE, DC_OUT };

extern "C" int r4d_rad_dflash_conv_t4(const RadArgs* a, RadStream s) {
    if (!a) return R4D_NO(RAD_E_INVAL);
    const char* dtype = r4d_gets(a, "dtype");
    if (dtype && std::strcmp(dtype, "bf16") != 0) return R4D_NO(RAD_E_DTYPE);

    const RadTensor* x  = r4d_opt(a, DC_X);
    const RadTensor* d  = r4d_opt(a, DC_DELTA);
    const RadTensor* bs = r4d_opt(a, DC_BASE);
    const RadTensor* o  = r4d_opt(a, DC_OUT);
    if (!x || !d || !bs || !o) return R4D_NO(RAD_E_INVAL);

    R4D_DT(x, RAD_BF16);
    R4D_DT(d, RAD_BF16);
    R4D_DT(bs, RAD_BF16);
    R4D_DT(o, RAD_BF16);

    if (x->rank != 2 || o->rank != 2 || d->rank < 2) return R4D_NO(RAD_E_SHAPE);
    if (!r4d_contig(x) || !r4d_contig(o) || !r4d_contig(bs)) return R4D_NO(RAD_E_STRIDE);

    /* out must not alias x because tap > 0 reads input row t - tap. */
    if (x->data == o->data) return R4D_NO(RAD_E_INVAL);

    const long long T = x->shape[0];
    const long long H = x->shape[1];
    if (o->shape[0] != T || o->shape[1] != H) return R4D_NO(RAD_E_SHAPE);
    if (T < 0 || H <= 0) return R4D_NO(RAD_E_SHAPE);

    const long long dpitch = r4d_row_pitch(d);
    if (dpitch < 0) return R4D_NO(RAD_E_STRIDE);

    const int taps  = (int)r4d_geti_or(a, "taps", 4);
    const int group = (int)r4d_geti_or(a, "group_size", 16);
    const int NG    = (int)r4d_geti_or(a, "NG", 0);
    const int bsz   = (int)r4d_geti_or(a, "block_size", 0);
    if (taps != 4 || group != 16 || NG <= 0 || bsz <= 0) return R4D_NO(RAD_E_INVAL);
    if (bsz & (bsz - 1)) return R4D_NO(RAD_E_INVAL);
    if (H % (group * DFC_VEC) != 0 || NG != H / group) return R4D_NO(RAD_E_SHAPE);
    if (dpitch != 2LL * taps * NG) return R4D_NO(RAD_E_STRIDE);
    if (r4d_numel(bs) < (long long)taps * H) return R4D_NO(RAD_E_SHAPE);

    if (!r4d_aligned(x->data, 16) || !r4d_aligned(bs->data, 16) || !r4d_aligned(o->data, 16))
        return R4D_NO(RAD_E_ALIGN);

    const bool chain = r4d_geti_or(a, "chain", 0) != 0 && T <= 64;
    return R4D_RAW(dflash_conv_t4_launch(x->data, d->data, bs->data, o->data, (int)T,
                                         (int)H, (int)dpitch, NG, taps, group, bsz, s, chain));
}
