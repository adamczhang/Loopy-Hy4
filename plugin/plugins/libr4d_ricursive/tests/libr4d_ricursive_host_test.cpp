/* libr4d_ricursive_host_test.cpp -- host unit tests for libr4d_ricursive schemas, rows,
 * shape hooks, and FP32 reference arithmetic (builds and runs without ROCm). */
#include "r4d_plugin.h"
#include "rad_abi_layout.h"
#include "rad_test.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

/* ABI exports from r4d_rows.cpp (no ROCm dependency). */
extern "C" {
uint32_t             rad_plugin_abi_version(void);
uint64_t             rad_plugin_abi_layout(void);
const RadPluginInfo* rad_plugin_info(void);
int                  rad_kernel_schema_count(void);
const RadOpSchema*   rad_kernel_schema_at(int);
int                  rad_kernel_count(void);
const RadKernelInfo* rad_kernel_at(int);
int                  rad_kernel_concurrent(int);
int                  rad_kernel_chain(int);
int                  rad_kernel_collective(int);
}

/* Minimal host link stubs for HIP launch and scratch symbols referenced by r4d_rows.cpp. */
extern "C" {
int     r4d_rad_attn_window_h128_gqa10_bf16(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int     r4d_rad_attn_window_h128_gqa10_i8(const RadArgs*, RadStream)   { return RAD_E_UNSUPPORTED; }
int64_t r4d_rad_attn_window_h128_gqa10_scratch(const RadArgs*) {
    return 192LL * 40 * (128 + 4) * 4 + 128LL * 2 * 4;
}
int     r4d_rad_dflash_conv_t4(const RadArgs*, RadStream)              { return RAD_E_UNSUPPORTED; }
int     r4d_rad_valres_lerp(const RadArgs*, RadStream)                 { return RAD_E_UNSUPPORTED; }
}

namespace {

const RadOpSchema* find_schema(const char* op) {
    const int n = rad_kernel_schema_count();
    for (int i = 0; i < n; ++i) {
        const RadOpSchema* s = rad_kernel_schema_at(i);
        if (s && s->op && std::strcmp(s->op, op) == 0) return s;
    }
    return nullptr;
}

const RadKernelInfo* find_kernel(const char* name) {
    const int n = rad_kernel_count();
    for (int i = 0; i < n; ++i) {
        const RadKernelInfo* k = rad_kernel_at(i);
        if (k && k->name && std::strcmp(k->name, name) == 0) return k;
    }
    return nullptr;
}

const RadConstraint* find_constraint(const RadKernelInfo* k, const char* key) {
    if (!k) return nullptr;
    for (int i = 0; i < k->n_constraints; ++i) {
        if (k->constraints[i].key && std::strcmp(k->constraints[i].key, key) == 0)
            return &k->constraints[i];
    }
    return nullptr;
}

RadParam p_int(const char* k, long long v) {
    RadParam p{};
    p.key  = k;
    p.kind = RAD_P_INT;
    p.ival = v;
    return p;
}

RadParam p_str(const char* k, const char* s) {
    RadParam p{};
    p.key  = k;
    p.kind = RAD_P_STR;
    p.sval = s;
    return p;
}

float bf16_to_f32_ref(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

uint16_t f32_to_bf16_rtne_ref(float f) {
    return rad_f32_to_bf16(f);
}

void valres_lerp_host_ref(const uint16_t* vr, const uint16_t* nm,
                          float lambda_val, uint16_t* out,
                          int M, int hidden, int vr_ld, int nm_ld, int o_ld) {
    const float blend = 1.0f / (1.0f + std::exp(-lambda_val));
    for (int m = 0; m < M; ++m) {
        for (int i = 0; i < hidden; ++i) {
            const float a = bf16_to_f32_ref(vr[(size_t)m * vr_ld + i]);
            const float b = bf16_to_f32_ref(nm[(size_t)m * nm_ld + i]);
            const float y = a + blend * (b - a);
            out[(size_t)m * o_ld + i] = f32_to_bf16_rtne_ref(y);
        }
    }
}

void dflash_conv_t4_g16_host_ref(const uint16_t* x, const uint16_t* delta,
                                  const uint16_t* base, uint16_t* out,
                                  int T, int H, int dpitch, int NG, int block_size) {
    constexpr int TAPS = 4;
    constexpr int GROUP = 16;
    const int mask = block_size - 1;
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < H; ++h) {
            const int g = h / GROUP;
            const float d0 = bf16_to_f32_ref(delta[(size_t)t * dpitch + g]);
            const float b0 = bf16_to_f32_ref(base[h]);
            const float x0 = bf16_to_f32_ref(x[(size_t)t * H + h]);
            float acc = (b0 + d0) * x0;
            for (int tap = 1; tap < TAPS; ++tap) {
                if ((t & mask) >= tap) {
                    const float bt = bf16_to_f32_ref(base[(size_t)tap * H + h]);
                    const float dt = bf16_to_f32_ref(delta[(size_t)t * dpitch + (size_t)tap * NG + g]);
                    const float xt = bf16_to_f32_ref(x[(size_t)(t - tap) * H + h]);
                    acc += (bt + dt) * xt;
                }
            }
            out[(size_t)t * H + h] = f32_to_bf16_rtne_ref(acc);
        }
    }
}

}  /* namespace */

TEST(exports_match_abi_46_and_plugin_info) {
    CHECK_EQ(rad_plugin_abi_version(), (uint32_t)RAD_ABI_VERSION);
    CHECK_EQ(rad_plugin_abi_version(), 46u);
    CHECK_EQ(rad_plugin_abi_layout(), rad_abi_layout());
    const RadPluginInfo* info = rad_plugin_info();
    REQUIRE(info != nullptr);
    CHECK_EQ(info->kind, (uint32_t)RAD_PLUGIN_KERNEL);
    CHECK(std::strcmp(info->name, "libr4d_ricursive") == 0);
    CHECK(std::strcmp(info->build_target, "gfx1201") == 0);
    CHECK(rad_kernel_schema_at(-1) == nullptr);
    CHECK(rad_kernel_schema_at(rad_kernel_schema_count()) == nullptr);
    CHECK(rad_kernel_at(-1) == nullptr);
    CHECK(rad_kernel_at(rad_kernel_count()) == nullptr);
}

TEST(schemas_match_four_ricursive_ops) {
    CHECK_EQ(rad_kernel_schema_count(), 4);

    const RadOpSchema* ap = find_schema("attn_paged");
    const RadOpSchema* aq = find_schema("attn_paged_qrow");
    const RadOpSchema* dc = find_schema("dflash_conv");
    const RadOpSchema* vl = find_schema("valres_lerp");
    REQUIRE(ap != nullptr && aq != nullptr && dc != nullptr && vl != nullptr);

    /* attn_paged and attn_paged_qrow share the exact 13-param, 8-operand stock contract. */
    CHECK_EQ(ap->n_params, 13);
    CHECK_EQ(ap->n_operands, 8);
    CHECK_EQ(aq->n_params, 13);
    CHECK_EQ(aq->n_operands, 8);
    const char* ap_keys[13] = {
        "q_len", "head_dim", "gqa", "block_size", "causal", "window",
        "q_dtype", "kv_dtype", "scale", "max_ctx", "n_head", "max_seqs", "prefill_fp8"
    };
    for (int i = 0; i < 13; ++i) {
        CHECK(std::strcmp(ap->params[i].key, ap_keys[i]) == 0);
        CHECK(std::strcmp(aq->params[i].key, ap_keys[i]) == 0);
        CHECK_EQ(ap->params[i].type, aq->params[i].type);
        CHECK_EQ(ap->params[i].required, aq->params[i].required);
    }
    CHECK_EQ(ap->params[3].required, (int)RAD_DERIVED);
    CHECK_EQ(ap->params[8].type, (int)RAD_P_F64);
    CHECK_EQ(ap->params[8].required, (int)RAD_OPTIONAL);
    CHECK_EQ(ap->operands[4].optional, 1);
    CHECK_EQ(ap->operands[5].optional, 1);
    CHECK_EQ(ap->operands[6].optional, 1);
    CHECK_EQ(ap->operands[7].role, (int)RAD_OPD_OUT);

    /* dflash_conv matches stock 7-param, 4-operand contract. */
    CHECK_EQ(dc->n_params, 7);
    CHECK_EQ(dc->n_operands, 4);
    CHECK(std::strcmp(dc->params[2].key, "taps") == 0);
    CHECK(std::strcmp(dc->params[3].key, "group_size") == 0);
    CHECK_EQ(dc->operands[2].role, (int)RAD_OPD_WEIGHT);
    CHECK_EQ(dc->operands[3].role, (int)RAD_OPD_OUT);

    /* valres_lerp has 3 params and 4 operands. */
    CHECK_EQ(vl->n_params, 3);
    CHECK_EQ(vl->n_operands, 4);
    CHECK(std::strcmp(vl->params[0].key, "M") == 0);
    CHECK(std::strcmp(vl->params[1].key, "hidden") == 0);
    CHECK(std::strcmp(vl->params[2].key, "dtype") == 0);
    CHECK_EQ(vl->params[2].type, (int)RAD_P_STR);
    CHECK(std::strcmp(vl->operands[0].name, "valres") == 0);
    CHECK(std::strcmp(vl->operands[1].name, "normed") == 0);
    CHECK(std::strcmp(vl->operands[2].name, "lambda") == 0);
    CHECK_EQ(vl->operands[2].role, (int)RAD_OPD_WEIGHT);
    CHECK(std::strcmp(vl->operands[3].name, "out") == 0);
    CHECK_EQ(vl->operands[3].role, (int)RAD_OPD_OUT);
}

TEST(kernel_rows_and_constraints_are_valid) {
    CHECK_EQ(rad_kernel_count(), 6);
    const char* expected_names[6] = {
        "attn_window_h128_gqa10_bf16kv",
        "attn_window_h128_gqa10_i8kv",
        "attn_qrow_h128_gqa10_bf16kv",
        "attn_qrow_h128_gqa10_i8kv",
        "dflash_conv_t4_g16_bf16",
        "valres_lerp_bf16",
    };
    for (int i = 0; i < 6; ++i) {
        const RadKernelInfo* k = find_kernel(expected_names[i]);
        REQUIRE(k != nullptr);
        CHECK_EQ(k->domain, (int)RAD_DOMAIN_DEVICE);
        CHECK(k->launch != nullptr);
        CHECK_EQ(rad_kernel_concurrent(i), 1);
        CHECK_EQ(rad_kernel_chain(i), 2);
        CHECK_EQ(rad_kernel_collective(i), 0);
    }
    CHECK_EQ(rad_kernel_chain(-1), 0);
    CHECK_EQ(rad_kernel_chain(rad_kernel_count()), 0);

    const RadKernelInfo* abf = find_kernel("attn_window_h128_gqa10_bf16kv");
    const RadKernelInfo* ai8 = find_kernel("attn_window_h128_gqa10_i8kv");
    const RadKernelInfo* qbf = find_kernel("attn_qrow_h128_gqa10_bf16kv");
    const RadKernelInfo* qi8 = find_kernel("attn_qrow_h128_gqa10_i8kv");
    REQUIRE(abf && ai8 && qbf && qi8);
    CHECK(abf->opd_shape != nullptr);
    CHECK(ai8->opd_shape != nullptr);
    CHECK(qbf->opd_shape == nullptr);
    CHECK(qi8->opd_shape == nullptr);
    CHECK(abf->scratch != nullptr);
    CHECK_EQ(abf->scratch(nullptr), 4056064LL);
    CHECK_EQ(find_constraint(abf, "head_dim")->ival, 128LL);
    CHECK_EQ(find_constraint(abf, "gqa")->ival, 10LL);
    CHECK_EQ(find_constraint(abf, "block_size")->ival, 16LL);
    CHECK(std::strcmp(find_constraint(abf, "kv_dtype")->sval, "bf16") == 0);
    CHECK(std::strcmp(find_constraint(ai8, "kv_dtype")->sval, "i8") == 0);

    const RadKernelInfo* dc = find_kernel("dflash_conv_t4_g16_bf16");
    REQUIRE(dc != nullptr);
    CHECK_EQ(find_constraint(dc, "taps")->ival, 4LL);
    CHECK_EQ(find_constraint(dc, "group_size")->ival, 16LL);
    CHECK_EQ(find_constraint(dc, "hidden_size")->op, (int)RAD_C_DIV);
    CHECK_EQ(find_constraint(dc, "hidden_size")->ival, 128LL);
}

TEST(opd_shape_covers_bf16_i8_dflash_and_valres) {
    /* attn_paged with bf16 KV cache -> last dim 2 * 128 = 256. */
    RadParam ap_bf16[] = {
        p_int("q_len", 8), p_int("head_dim", 128), p_int("gqa", 10), p_int("block_size", 16),
        p_int("n_head", 80), p_int("ctx", 64), p_str("q_dtype", "bf16"), p_str("kv_dtype", "bf16"),
    };
    RadOpdDesc d{};
    CHECK_EQ(r4d_shape_attn_paged(ap_bf16, 8, 1, &d), RAD_OK);
    CHECK_EQ(d.dtype, (uint32_t)RAD_BF16);
    CHECK_EQ(d.rank, 4u);
    CHECK_EQ(d.shape[0], 4LL);
    CHECK_EQ(d.shape[1], 8LL);
    CHECK_EQ(d.shape[2], 16LL);
    CHECK_EQ(d.shape[3], 256LL);

    /* attn_paged with i8 KV cache -> last dim 2 * 128 + 4 = 260. */
    RadParam ap_i8[] = {
        p_int("q_len", 8), p_int("head_dim", 128), p_int("gqa", 10), p_int("block_size", 16),
        p_int("n_head", 80), p_int("ctx", 64), p_str("q_dtype", "bf16"), p_str("kv_dtype", "i8"),
    };
    CHECK_EQ(r4d_shape_attn_paged(ap_i8, 8, 1, &d), RAD_OK);
    CHECK_EQ(d.dtype, (uint32_t)RAD_I8);
    CHECK_EQ(d.shape[3], 260LL);

    /* dflash_conv with taps=4, group_size=16, H=5120, NG=320. */
    RadParam dc_p[] = {
        p_int("T", 16), p_int("hidden_size", 5120), p_int("taps", 4),
        p_int("group_size", 16), p_int("NG", 320), p_int("block_size", 16), p_str("dtype", "bf16"),
    };
    CHECK_EQ(r4d_shape_dflash_conv(dc_p, 7, 1, &d), RAD_OK);
    CHECK_EQ(d.rank, 4u);
    CHECK_EQ(d.shape[0], 16LL);
    CHECK_EQ(d.shape[1], 2LL);
    CHECK_EQ(d.shape[2], 4LL);
    CHECK_EQ(d.shape[3], 320LL);
    CHECK_EQ(r4d_shape_dflash_conv(dc_p, 7, 2, &d), RAD_OK);
    CHECK_EQ(d.rank, 2u);
    CHECK_EQ(d.shape[0], 4LL);
    CHECK_EQ(d.shape[1], 5120LL);

    RadParam dc_bad[] = {
        p_int("T", 16), p_int("hidden_size", 5120), p_int("taps", 4),
        p_int("group_size", 16), p_int("NG", 319), p_int("block_size", 16), p_str("dtype", "bf16"),
    };
    CHECK_EQ(r4d_shape_dflash_conv(dc_bad, 7, 0, &d), RAD_E_UNSUPPORTED);

    /* valres_lerp: [M, hidden], [M, hidden], [1], [M, hidden]. */
    RadParam vl_p[] = { p_int("M", 4), p_int("hidden", 5120), p_str("dtype", "bf16") };
    CHECK_EQ(r4d_shape_valres_lerp(vl_p, 3, 0, &d), RAD_OK);
    CHECK_EQ(d.shape[0], 4LL);
    CHECK_EQ(d.shape[1], 5120LL);
    CHECK_EQ(r4d_shape_valres_lerp(vl_p, 3, 2, &d), RAD_OK);
    CHECK_EQ(d.rank, 1u);
    CHECK_EQ(d.shape[0], 1LL);

    RadParam vl_bad[] = { p_int("M", 0), p_int("hidden", 5120), p_str("dtype", "bf16") };
    CHECK_EQ(r4d_shape_valres_lerp(vl_bad, 3, 0, &d), RAD_E_UNSUPPORTED);
}

TEST(valres_lerp_reference_matches_fp32_rtne_math) {
    constexpr int M = 3;
    constexpr int H = 16;
    std::vector<uint16_t> vr(M * H), nm(M * H), out(M * H);
    for (int i = 0; i < M * H; ++i) {
        vr[i] = f32_to_bf16_rtne_ref((float)(i - 20) * 0.25f);
        nm[i] = f32_to_bf16_rtne_ref((float)(25 - i) * 0.5f);
    }

    /* Case 1: lambda = 0.0 -> blend = 0.5 exact midpoint. */
    valres_lerp_host_ref(vr.data(), nm.data(), 0.0f, out.data(), M, H, H, H, H);
    for (int i = 0; i < M * H; ++i) {
        const float expected = 0.5f * (bf16_to_f32_ref(vr[i]) + bf16_to_f32_ref(nm[i]));
        CHECK_EQ(out[i], f32_to_bf16_rtne_ref(expected));
    }

    /* Case 2: bf16 lambda = +20.0 -> blend ~ 1.0 -> out matches exact formula and is close to nm. */
    const uint16_t lam_pos = f32_to_bf16_rtne_ref(20.0f);
    const float lam_pos_f = bf16_to_f32_ref(lam_pos);
    const float blend_pos = 1.0f / (1.0f + std::exp(-lam_pos_f));
    valres_lerp_host_ref(vr.data(), nm.data(), lam_pos_f, out.data(), M, H, H, H, H);
    for (int i = 0; i < M * H; ++i) {
        const float a = bf16_to_f32_ref(vr[i]);
        const float b = bf16_to_f32_ref(nm[i]);
        CHECK_EQ(out[i], f32_to_bf16_rtne_ref(a + blend_pos * (b - a)));
        CHECK(std::fabs(bf16_to_f32_ref(out[i]) - b) < 1e-6f);
    }

    /* Case 3: bf16 lambda = -20.0 -> blend ~ 0.0 -> out matches exact formula and is close to vr. */
    const uint16_t lam_neg = f32_to_bf16_rtne_ref(-20.0f);
    const float lam_neg_f = bf16_to_f32_ref(lam_neg);
    const float blend_neg = 1.0f / (1.0f + std::exp(-lam_neg_f));
    valres_lerp_host_ref(vr.data(), nm.data(), lam_neg_f, out.data(), M, H, H, H, H);
    for (int i = 0; i < M * H; ++i) {
        const float a = bf16_to_f32_ref(vr[i]);
        const float b = bf16_to_f32_ref(nm[i]);
        CHECK_EQ(out[i], f32_to_bf16_rtne_ref(a + blend_neg * (b - a)));
        CHECK(std::fabs(bf16_to_f32_ref(out[i]) - a) < 1e-6f);
    }

    /* Case 4: f32 negative fractional lambda = -1.25. */
    valres_lerp_host_ref(vr.data(), nm.data(), -1.25f, out.data(), M, H, H, H, H);
    const float blend = 1.0f / (1.0f + std::exp(1.25f));
    CHECK(blend > 0.22f && blend < 0.23f);
    for (int i = 0; i < M * H; ++i) {
        const float a = bf16_to_f32_ref(vr[i]);
        const float b = bf16_to_f32_ref(nm[i]);
        CHECK_EQ(out[i], f32_to_bf16_rtne_ref(a + blend * (b - a)));
    }
}

TEST(dflash_conv_t4_g16_reference_matches_block_mask) {
    constexpr int T = 18;
    constexpr int H = 128;
    constexpr int TAPS = 4;
    constexpr int GROUP = 16;
    constexpr int NG = H / GROUP;
    constexpr int B = 16;
    const int dpitch = 2 * TAPS * NG;

    std::vector<uint16_t> x((size_t)T * H), delta((size_t)T * dpitch, 0), base((size_t)TAPS * H), out((size_t)T * H, 0);
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < H; ++h) {
            x[(size_t)t * H + h] = f32_to_bf16_rtne_ref((float)(t + 1) * 0.125f + (float)(h % 7) * 0.25f);
        }
        for (int tap = 0; tap < TAPS; ++tap) {
            for (int g = 0; g < NG; ++g) {
                delta[(size_t)t * dpitch + (size_t)tap * NG + g] =
                    f32_to_bf16_rtne_ref(0.0625f * (float)(tap + 1));
            }
        }
    }
    for (int tap = 0; tap < TAPS; ++tap) {
        for (int h = 0; h < H; ++h) {
            base[(size_t)tap * H + h] = f32_to_bf16_rtne_ref(0.5f / (float)(tap + 1));
        }
    }

    dflash_conv_t4_g16_host_ref(x.data(), delta.data(), base.data(), out.data(), T, H, dpitch, NG, B);

    /* At t = 16 (start of block 1), taps >= 1 must be masked out: only tap 0 contributes. */
    const float b0 = bf16_to_f32_ref(base[0]);
    const float d0 = bf16_to_f32_ref(delta[16 * dpitch]);
    const float x16 = bf16_to_f32_ref(x[16 * H]);
    CHECK_EQ(out[16 * H], f32_to_bf16_rtne_ref((b0 + d0) * x16));

    /* At t = 3 (inside block 0), all 4 taps (0, 1, 2, 3) contribute. */
    float sum3 = 0.0f;
    for (int tap = 0; tap < TAPS; ++tap) {
        const float bt = bf16_to_f32_ref(base[(size_t)tap * H]);
        const float dt = bf16_to_f32_ref(delta[(size_t)3 * dpitch + (size_t)tap * NG]);
        const float xt = bf16_to_f32_ref(x[(size_t)(3 - tap) * H]);
        sum3 += (bt + dt) * xt;
    }
    CHECK_EQ(out[3 * H], f32_to_bf16_rtne_ref(sum3));
}

RAD_TEST_MAIN()
