/* r4d_plugin.h -- host declarations shared by libr4d_ricursive translation units.
 *
 * r4d_rows.cpp and r4d_shapes.cpp are pure host C++ and include only this header and the
 * Radiance ABI headers. Nothing in this file may include r4d.h or <hip/hip_runtime.h> so schema
 * tables, shape hooks, and host unit tests compile without ROCm.
 */
#ifndef RAD_R4D_RICURSIVE_PLUGIN_H
#define RAD_R4D_RICURSIVE_PLUGIN_H

#include "r4d_args.h"

/* Priority levels matching Radiance selector rules. */
enum {
    R4D_PRIO_ATTN_DECODE  = 70,
    R4D_PRIO_ATTN_PREFILL = 60,
    R4D_PRIO_ATTN_WINDOW  = 50,
    R4D_PRIO_ONLY         = 50,
};

extern "C" {

/* Paged and windowed attention (r4d_attn_paged_gqa10.hip). */
int     r4d_rad_attn_window_h128_gqa10_bf16(const RadArgs*, RadStream);
int     r4d_rad_attn_window_h128_gqa10_i8(const RadArgs*, RadStream);
int64_t r4d_rad_attn_window_h128_gqa10_scratch(const RadArgs*);

/* DFlash2 4-tap grouped dynamic depthwise convolution (r4d_dflash_conv_t4_g16_bf16.hip). */
int     r4d_rad_dflash_conv_t4(const RadArgs*, RadStream);

/* Value-residual FP32 lerp blend (r4d_valres.hip). */
int     r4d_rad_valres_lerp(const RadArgs*, RadStream);

/* Shape hooks (r4d_shapes.cpp). */
int     r4d_shape_attn_paged(const RadParam*, int, int, RadOpdDesc*);
int     r4d_shape_dflash_conv(const RadParam*, int, int, RadOpdDesc*);
int     r4d_shape_valres_lerp(const RadParam*, int, int, RadOpdDesc*);

}  /* extern "C" */

#endif  /* RAD_R4D_RICURSIVE_PLUGIN_H */
