/* ricursive_exl3.cpp -- Ricursive (Ripple-65B-Preview / RicursiveForCausalLM) EXL3-V3 plugin.
 *
 * Implements Plugin ABI 46 for (ricursive, exl3) with rad_arch_serves_imports() == 0:
 *   - Dense PeriNorm Transformer trunk (BF16 and EXL3-V3 mad across TP1, TP2, TP4):
 *       embed_lookup scaled by embed_scale before seeding value_residual;
 *       4 PeriNorm RMSNorm weights per layer (wadd = 0.0, eps = 1e-6);
 *       per-head Q/K RMSNorm;
 *       valres_lerp blending value_residual and attn_norm output before v_proj;
 *       4:1 hybrid attention: sliding_attention (window = sliding_window, NeoX RoPE)
 *         in RAD_KV_WINDOW vs full_attention (window = 0, NoPE) in RAD_KV_FULL;
 *       gated attention (attn_gate + gate_full_precision = true) via Exl3Aq sigmoid_mul
 *         or act_mul / sigmoid + mul;
 *       clamped SwiGLU (swiglu_clamped with limit = ffn_clamp_threshold, no silu_mul AQ bypass);
 *       untied lm_head (BF16 or EXL3-V3 natural/R16).
 *   - Official DFlash2 drafter (dflash2_ricursive.h): 5 layers (4 sliding + 1 full NoPE),
 *       dedicated RAD_KV_FULL KV group (window = 0), 4-tap grouped conv, block_size = 16,
 *       selector_rank = 256, selector_top_k = 32, and drafter query embed_scale = 1.0.
 */
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include <arch/rad_arch.h>
#include <arch/rad_block_hc.h>
#include <arch/rad_gemma4_dflash.h>
#include "exl3_dense_op.h"
#include "exl3_fuse.h"
#include "exl3i_rerank.h"
#include "dflash2_ricursive.h"

namespace ricursive_exl3 {

using namespace rad::arch;
using namespace rad::exl3;
using gemma4::dflash_kind;

struct RicursiveSpec {
    double embed_scale = 1.0;
    double ffn_clamp = 0.0;
    int64_t sliding_window = 1024;
    bool use_valres = true;
    bool use_gated_attention = true;
    bool gate_full_precision = true;
    std::vector<int> is_full;
};

static const char* meta_val(const RadModelMeta* m, const char* key) {
    if (!m || !key) return nullptr;
    for (int i = 0; i < m->n_kv; ++i)
        if (m->kv_key[i] && !std::strcmp(m->kv_key[i], key)) return m->kv_val[i];
    return nullptr;
}

static bool parse_strict_i64(const char* s, int64_t* out) {
    if (!s || !*s) return false;
    while (*s == ' ' || *s == '\t' || *s == '\n' || *s == '\r') ++s;
    if (!*s) return false;
    const char* p = s;
    if (*p == '-' || *p == '+') ++p;
    if (*p < '0' || *p > '9') return false;
    char* end = nullptr;
    errno = 0;
    const long long v = std::strtoll(s, &end, 10);
    if (errno == ERANGE || end == s) return false;
    while (*end == ' ' || *end == '\t' || *end == '\n' || *end == '\r') ++end;
    if (*end != '\0') return false;
    *out = (int64_t)v;
    return true;
}

static int read_dflash_trained_block(const RadModelMeta* meta, int64_t* out_trained) {
    *out_trained = 0;
    for (const char* k : { "draft.block_size", "draft.dflash_config.block_size" }) {
        const char* s = meta_val(meta, k);
        if (!s || !*s || !std::strcmp(s, "null")) continue;
        int64_t bs = 0;
        if (!parse_strict_i64(s, &bs) || bs < 2 || (bs & (bs - 1)) != 0) {
            std::fprintf(stderr, "radiance: ricursive_exl3: %s is '%s': must be a power of "
                                 "two >= 2\n", k, s);
            return RAD_E_FORMAT;
        }
        if (*out_trained == 0) *out_trained = bs;
    }
    return RAD_OK;
}

static int parse_strict_layer_ids(const char* key, const char* s, int64_t n_layer, int* out,
                                  int max_ids, int* out_count) {
    *out_count = 0;
    if (!s || !*s) return RAD_OK;

    auto is_ws = [](char ch) {
        return ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r';
    };

    int n = 0;
    const char* p = s;
    while (*p) {
        while (*p && is_ws(*p)) ++p;
        if (!*p) break;
        const char* tok = p;
        while (*p && !is_ws(*p)) ++p;
        const size_t len = (size_t)(p - tok);

        if (n >= max_ids) {
            std::fprintf(stderr, "radiance: ricursive_exl3: %s names more than %d layer IDs\n",
                         key, max_ids);
            return RAD_E_INVAL;
        }
        for (size_t i = 0; i < len; ++i) {
            if (tok[i] < '0' || tok[i] > '9') {
                std::fprintf(stderr, "radiance: ricursive_exl3: %s contains invalid layer ID "
                                     "'%.*s'\n", key, (int)len, tok);
                return RAD_E_INVAL;
            }
        }
        int64_t v = 0;
        bool oob = false;
        for (size_t i = 0; i < len; ++i) {
            const int64_t d = tok[i] - '0';
            if (v > (INT64_MAX - d) / 10 || v * 10 + d >= n_layer) {
                oob = true;
                break;
            }
            v = v * 10 + d;
        }
        if (oob || v < 0 || v >= n_layer) {
            std::fprintf(stderr, "radiance: ricursive_exl3: %s layer ID '%.*s' is out of range "
                                 "[0, %lld)\n", key, (int)len, tok, (long long)n_layer);
            return RAD_E_INVAL;
        }
        for (int i = 0; i < n; ++i) {
            if (out[i] == (int)v) {
                std::fprintf(stderr, "radiance: ricursive_exl3: %s contains duplicate layer ID "
                                     "%d\n", key, (int)v);
                return RAD_E_INVAL;
            }
        }
        out[n++] = (int)v;
    }
    *out_count = n;
    return RAD_OK;
}

static int parse_opt_double(const RadModelMeta* m, const char* key, double dflt, double* out) {
    const char* s = meta_text_gets(m, key, nullptr);
    if (!s || !*s || !std::strcmp(s, "null")) {
        *out = dflt;
        return RAD_OK;
    }
    char* end = nullptr;
    const double v = std::strtod(s, &end);
    if (end == s) {
        fprintf(stderr, "radiance: ricursive_exl3: '%s' = '%s' is not a valid number\n", key, s);
        return RAD_E_INVAL;
    }
    while (*end == ' ' || *end == '\t' || *end == '\n') ++end;
    if (*end != '\0' || !std::isfinite(v)) {
        fprintf(stderr, "radiance: ricursive_exl3: '%s' = '%s' is not a finite number\n", key, s);
        return RAD_E_INVAL;
    }
    *out = v <= 0.0 ? dflt : v;
    return RAD_OK;
}

static int read_spec(const RadModelMeta* meta, RicursiveSpec& s) {
    if (!meta || meta->n_layers <= 0) return RAD_E_INVAL;

    const char* act = meta_text_gets(meta, "hidden_act", "silu");
    if (std::strcmp(act, "silu") != 0) {
        fprintf(stderr, "radiance: ricursive_exl3: hidden_act '%s' is unsupported; requires silu\n",
                act);
        return RAD_E_INVAL;
    }
    if (meta_text_getb(meta, "attention_bias", false)) {
        fprintf(stderr, "radiance: ricursive_exl3: attention_bias=true is unsupported\n");
        return RAD_E_INVAL;
    }
    if (meta_text_getb(meta, "mlp_bias", false)) {
        fprintf(stderr, "radiance: ricursive_exl3: mlp_bias=true is unsupported\n");
        return RAD_E_INVAL;
    }
    if (meta_text_getb(meta, "tie_word_embeddings", false)) {
        fprintf(stderr, "radiance: ricursive_exl3: tie_word_embeddings=true is unsupported\n");
        return RAD_E_UNSUPPORTED;
    }

    RAD_ARCH_TRY(parse_opt_double(meta, "embed_scale", 1.0, &s.embed_scale));
    RAD_ARCH_TRY(parse_opt_double(meta, "ffn_clamp_threshold", 0.0, &s.ffn_clamp));

    s.use_valres = meta_text_getb(meta, "use_valres", true);
    s.use_gated_attention = meta_text_getb(meta, "use_gated_attention", true);
    s.gate_full_precision = meta_text_getb(meta, "gate_full_precision", true);
    if (s.use_gated_attention && !s.gate_full_precision) {
        fprintf(stderr, "radiance: ricursive_exl3: gate_full_precision=false is refused when "
                        "use_gated_attention=true\n");
        return RAD_E_INVAL;
    }

    s.sliding_window = meta_text_geti(meta, "sliding_window", 1024);
    const char* lt = meta_text_gets(meta, "layer_types", nullptr);
    if (lt && *lt) {
        RAD_ARCH_TRY(parse_layer_kinds("ricursive", lt, {"full_attention"}, "sliding_attention",
                                       &s.is_full));
        if ((int64_t)s.is_full.size() != meta->n_layers) {
            fprintf(stderr, "radiance: ricursive_exl3: layer_types names %zu layers, model has %lld\n",
                    s.is_full.size(), (long long)meta->n_layers);
            return RAD_E_INVAL;
        }
    } else {
        s.is_full.resize((size_t)meta->n_layers);
        for (int64_t l = 0; l < meta->n_layers; ++l)
            s.is_full[(size_t)l] = ((l % 5) == 4) ? 1 : 0;
    }

    bool any_swa = false;
    for (int f : s.is_full) any_swa = any_swa || (f == 0);
    if (any_swa && s.sliding_window <= 0) {
        fprintf(stderr, "radiance: ricursive_exl3: sliding_window %lld must be > 0 for "
                        "sliding_attention layers\n", (long long)s.sliding_window);
        return RAD_E_INVAL;
    }
    return RAD_OK;
}

static int check_not_exl3i(RadBuilder* b, const char* name) {
    RadEncoding enc{};
    if (rad_weight_encoding(b, name, &enc, nullptr, nullptr) == RAD_OK &&
        rad_enc_is(&enc, EXL3I_SCHEME)) {
        fprintf(stderr, "radiance: ricursive_exl3: '%s' must remain BF16, not exl3i\n", name);
        return RAD_E_DTYPE;
    }
    return RAD_OK;
}

static rad_op decl_ar(RadBuilder* b, const Geom& g, rad_buf x, bool exact = false) {
    if (g.world <= 1) return 0;
    return exact ? decl_all_reduce_exact(b, g, x, g.n_embd, g.max_tok, g.dtype)
                 : decl_all_reduce(b, g, x);
}

/* ============================== Attention Sublayer ============================== */

struct AttnRicursive {
    struct Wire {
        rad_buf x = 0;
        rad_buf h = 0;
        rad_buf vr_seed = 0;
        rad_buf vr = 0;
        rad_buf q = 0;
        rad_buf k = 0;
        rad_buf v = 0;
        rad_buf g = 0;
        rad_buf sig = 0;
        rad_buf attn = 0;
        Exl3AqBuf* aq = nullptr;
    };

    Geom g{};
    Wire w{};
    int layer = 0;
    bool full = false;
    bool use_valres = false;
    bool use_gate = false;
    int64_t window = 0;
    rad_kvgroup kv = 0;

    rad_weight w_norm = 0, w_post_norm = 0, w_qn = 0, w_kn = 0, w_valres = 0;
    Exl3DenseWeight wt_q{}, wt_k{}, wt_v{}, wt_g{}, wt_o{};
    Exl3Aq aq_in{}, aq_o{};

    rad_op op_norm = 0, op_addnorm = 0, op_valres = 0;
    rad_op op_q = 0, op_k = 0, op_v = 0, op_g = 0;
    rad_op op_qnorm = 0, op_knorm = 0, op_qrope = 0, op_krope = 0;
    rad_op op_attn = 0, op_kv_store = 0;
    rad_op op_sigmoid = 0, op_mul = 0, op_gate_act = 0;
    rad_op op_o = 0, op_ar = 0, op_post_norm = 0, op_add = 0;

    int declare(RadBuilder* b, Names& nm, const Geom& geom, const RicursiveSpec& s, int l,
                rad_kvgroup group, const Wire& wire, const char* pre) {
        g = geom;
        w = wire;
        layer = l;
        full = s.is_full[(size_t)l] != 0;
        use_valres = s.use_valres;
        use_gate = s.use_gated_attention;
        window = full ? 0 : s.sliding_window;
        kv = group;

        const int64_t q_dim = g.q_dim(), kv_dim = g.kv_dim();
        const auto grp = grp_layer(l);

        RAD_ARCH_TRY(rad_bind_layer_kv(b, l, kv));

        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_norm.weight", l),
                              nm.ckpt("%s.%d.input_layernorm.weight", pre, l)));
        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_post_norm.weight", l),
                              nm.ckpt("%s.%d.post_attention_layernorm.weight", pre, l)));
        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_q_norm.weight", l),
                              nm.ckpt("%s.%d.self_attn.q_norm.weight", pre, l)));
        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_k_norm.weight", l),
                              nm.ckpt("%s.%d.self_attn.k_norm.weight", pre, l)));
        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_q.weight", l),
                              nm.ckpt("%s.%d.self_attn.q_proj.weight", pre, l)));
        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_k.weight", l),
                              nm.ckpt("%s.%d.self_attn.k_proj.weight", pre, l)));
        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_v.weight", l),
                              nm.ckpt("%s.%d.self_attn.v_proj.weight", pre, l)));
        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_output.weight", l),
                              nm.ckpt("%s.%d.self_attn.o_proj.weight", pre, l)));
        if (use_gate) {
            RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_gate.weight", l),
                                  nm.ckpt("%s.%d.self_attn.g_proj.weight", pre, l)));
        }
        if (use_valres) {
            RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_valres_lambda", l),
                                  nm.ckpt("%s.%d.self_attn.value_res_lambda", pre, l)));
        }

        w_norm = decl_w(b, nm.f("blk.%d.attn_norm.weight", l), RAD_F32, { g.n_embd },
                        RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp);
        w_post_norm = decl_w(b, nm.f("blk.%d.attn_post_norm.weight", l), RAD_F32, { g.n_embd },
                             RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp);
        w_qn = decl_w(b, nm.f("blk.%d.attn_q_norm.weight", l), RAD_F32, { g.head_dim },
                      RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp);
        w_kn = decl_w(b, nm.f("blk.%d.attn_k_norm.weight", l), RAD_F32, { g.head_dim },
                      RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp);
        if (!w_norm || !w_post_norm || !w_qn || !w_kn) return RAD_E_INVAL;

        if (use_valres) {
            w_valres = decl_w(b, nm.f("blk.%d.attn_valres_lambda", l), RAD_F32, { 1 },
                              RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp);
            if (!w_valres) return RAD_E_INVAL;
        }

        const bool kv_spanned = g.world > g.n_head_kv_all;
        const int64_t kv_lo = kv_spanned ? g.kv_off : 0;
        const int64_t kv_hi = kv_spanned ? g.kv_off + kv_dim : 0;
        const int64_t kv_tot = kv_spanned ? g.n_head_kv_all * g.head_dim : 0;

        RAD_ARCH_TRY(decl_exl3_weight(b, nm.f("blk.%d.attn_q.weight", l), q_dim, g.n_embd,
                                      RAD_SHARD_ROW, grp, 0, nullptr, &wt_q, g.world));
        RAD_ARCH_TRY(decl_exl3_weight_span(b, nm.f("blk.%d.attn_k.weight", l), kv_dim, g.n_embd,
                                           RAD_SHARD_ROW, grp, 0, nullptr, &wt_k, g.world,
                                           kv_lo, kv_hi, kv_tot));
        RAD_ARCH_TRY(decl_exl3_weight_span(b, nm.f("blk.%d.attn_v.weight", l), kv_dim, g.n_embd,
                                           RAD_SHARD_ROW, grp, 0, nullptr, &wt_v, g.world,
                                           kv_lo, kv_hi, kv_tot));
        if (use_gate) {
            RAD_ARCH_TRY(decl_exl3_weight(b, nm.f("blk.%d.attn_gate.weight", l), q_dim, g.n_embd,
                                          RAD_SHARD_ROW, grp, 0, nullptr, &wt_g, g.world));
        }
        RAD_ARCH_TRY(decl_exl3_weight(b, nm.f("blk.%d.attn_output.weight", l), g.n_embd, q_dim,
                                      RAD_SHARD_COL, grp, 0, nullptr, &wt_o, g.world));

        {
            const Exl3DenseWeight* ex[4] = {};
            int nex = 0;
            if (wt_q.is_exl3) ex[nex++] = &wt_q;
            if (wt_k.is_exl3) ex[nex++] = &wt_k;
            if (!use_valres && wt_v.is_exl3) ex[nex++] = &wt_v;
            if (use_gate && wt_g.is_exl3) ex[nex++] = &wt_g;
            if (nex == 4) RAD_ARCH_TRY(exl3_act_same("attn in", l, { ex[0], ex[1], ex[2], ex[3] }));
            else if (nex == 3) RAD_ARCH_TRY(exl3_act_same("attn in", l, { ex[0], ex[1], ex[2] }));
            else if (nex == 2) RAD_ARCH_TRY(exl3_act_same("attn in", l, { ex[0], ex[1] }));
        }

        op_norm = rw(b, RAD_OP(b, "rmsnorm",
                               RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                          RAD_F64("eps", g.eps), RAD_F64("wadd", g.wadd),
                                          RAD_STR("dtype", g.dtype)),
                               RAD_WEIGHTS(w_norm)),
                     { w.x }, { w.h });
        op_addnorm = decl_addnorm(b, g, g.wadd, w_norm, w.x, w.h);

        /* When use_valres is active, valres_lerp reads w.h, so aq_in covers {q, k[, g]} and
         * writes h_buf = w.h; v_proj reads the valres_lerp output w.vr without aq_in. */
        const rad_buf h_out = use_valres ? w.h : 0;
        if (use_valres) {
            if (use_gate) {
                RAD_ARCH_TRY(aq_in.declare(b, g.max_tok, g.n_embd, "rmsnorm", g.eps, g.wadd,
                                           g.act_dtype, { &wt_q, &wt_k, &wt_g }, w.aq, w.x, 0,
                                           w_norm, h_out));
            } else {
                RAD_ARCH_TRY(aq_in.declare(b, g.max_tok, g.n_embd, "rmsnorm", g.eps, g.wadd,
                                           g.act_dtype, { &wt_q, &wt_k }, w.aq, w.x, 0,
                                           w_norm, h_out));
            }
        } else {
            if (use_gate) {
                RAD_ARCH_TRY(aq_in.declare(b, g.max_tok, g.n_embd, "rmsnorm", g.eps, g.wadd,
                                           g.act_dtype, { &wt_q, &wt_k, &wt_v, &wt_g }, w.aq, w.x,
                                           0, w_norm, 0));
            } else {
                RAD_ARCH_TRY(aq_in.declare(b, g.max_tok, g.n_embd, "rmsnorm", g.eps, g.wadd,
                                           g.act_dtype, { &wt_q, &wt_k, &wt_v }, w.aq, w.x,
                                           0, w_norm, 0));
            }
        }
        if (aq_in.op && exl3_fuse_on(EXL3_FUSE_ADDNORM)) aq_in.declare_res(b, w.h);

        op_q = decl_exl3_proj(b, g.max_tok, q_dim, g.n_embd, g.dtype, wt_q, w.h, w.q, &aq_in, 0);
        op_k = decl_exl3_proj(b, g.max_tok, kv_dim, g.n_embd, g.dtype, wt_k, w.h, w.k, &aq_in, 1);
        if (use_valres) {
            op_valres = rw(b, RAD_OP(b, "valres_lerp",
                                     RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok),
                                                RAD_INT("hidden", g.n_embd),
                                                RAD_STR("dtype", g.dtype)),
                                     RAD_WEIGHTS(w_valres)),
                           { w.vr_seed, w.h }, { w.vr });
            op_v = decl_exl3_proj(b, g.max_tok, kv_dim, g.n_embd, g.dtype, wt_v, w.vr, w.v,
                                  nullptr, 0);
            if (use_gate)
                op_g = decl_exl3_proj(b, g.max_tok, q_dim, g.n_embd, g.dtype, wt_g, w.h, w.g,
                                      &aq_in, 2);
        } else {
            op_v = decl_exl3_proj(b, g.max_tok, kv_dim, g.n_embd, g.dtype, wt_v, w.h, w.v,
                                  &aq_in, 2);
            if (use_gate)
                op_g = decl_exl3_proj(b, g.max_tok, q_dim, g.n_embd, g.dtype, wt_g, w.h, w.g,
                                      &aq_in, 3);
        }

        op_qnorm = rw(b, RAD_OP(b, "rmsnorm",
                                RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok * g.n_head),
                                           RAD_INT("n", g.head_dim), RAD_F64("eps", g.eps),
                                           RAD_F64("wadd", g.wadd_qk), RAD_STR("dtype", g.dtype)),
                                RAD_WEIGHTS(w_qn)),
                      { w.q }, { w.q });
        op_knorm = rw(b, RAD_OP(b, "rmsnorm",
                                RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok * g.n_head_kv),
                                           RAD_INT("n", g.head_dim), RAD_F64("eps", g.eps),
                                           RAD_F64("wadd", g.wadd_qk), RAD_STR("dtype", g.dtype)),
                                RAD_WEIGHTS(w_kn)),
                      { w.k }, { w.k });

        if (!full) {
            op_qrope = rw(b, decl_rope(b, g, g.max_tok, g.head_dim, g.n_head, 0, g.head_dim,
                                       "neox"),
                          { w.q }, { w.q });
            op_krope = rw(b, decl_rope(b, g, g.max_tok, g.head_dim, g.n_head_kv, 0, g.head_dim,
                                       "neox"),
                          { w.k }, { w.k });
            if (!op_qrope || !op_krope) return RAD_E_INVAL;
        }

        /* Declare attn_paged before kv_store so rad_kv_block_size(b, kv) resolves cleanly. */
        op_attn = rw(b, RAD_OP(b, "attn_paged",
                               RAD_PARAMS(RAD_RANGE("q_len", 1, g.max_tok),
                                          RAD_INT("head_dim", g.head_dim), RAD_INT("gqa", g.gqa()),
                                          RAD_INT("causal", 1), RAD_INT("window", window),
                                          RAD_INT("n_head", g.n_head),
                                          RAD_INT("block_size", RAD_KV_BLOCK),
                                          RAD_INT("max_seqs", g.max_seqs),
                                          RAD_INT("max_ctx", g.max_ctx),
                                          RAD_STR("q_dtype", g.dtype),
                                          RAD_STR("kv_dtype", g.kv_dtype)),
                               RAD_NOWEIGHTS),
                     { w.q }, { w.attn });
        op_kv_store = rw(b, RAD_OP(b, "kv_store",
                                   RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok),
                                              RAD_INT("head_dim", g.head_dim),
                                              RAD_INT("n_head_kv", g.n_head_kv),
                                              RAD_INT("block_size", rad_kv_block_size(b, kv)),
                                              RAD_STR("kv_dtype", g.kv_dtype)),
                                   RAD_NOWEIGHTS),
                         { w.k, w.v }, {});

        if (use_gate) {
            op_sigmoid = rw(b, RAD_OP(b, "sigmoid",
                                      RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok * g.n_head),
                                                 RAD_INT("n", g.head_dim),
                                                 RAD_STR("dtype", g.dtype)),
                                      RAD_NOWEIGHTS),
                            { w.g }, { w.sig });
            op_mul = rw(b, RAD_OP(b, "mul",
                                  RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", q_dim),
                                             RAD_STR("dtype", g.dtype)),
                                  RAD_NOWEIGHTS),
                        { w.attn, w.sig }, { w.attn });
            if (exl3_fuse_on(EXL3_FUSE_GATE) && rad_op_declared(b, "act_mul")) {
                const rad_op o = RAD_OP(b, "act_mul",
                                        RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok * g.n_head),
                                                   RAD_INT("n", g.head_dim),
                                                   RAD_STR("act", "sigmoid"),
                                                   RAD_STR("dtype", g.dtype)),
                                        RAD_NOWEIGHTS);
                if (o && rad_op_resolved(b, o)) op_gate_act = rw(b, o, { w.g, w.attn }, { w.attn });
            }
            RAD_ARCH_TRY(aq_o.declare(b, g.max_tok, q_dim, "sigmoid_mul", 0.0, 0.0, g.act_dtype,
                                      { &wt_o }, w.aq, w.attn, w.g, 0, 0));
            op_o = decl_exl3_proj(b, g.max_tok, g.n_embd, q_dim, g.dtype, wt_o, w.attn, w.h,
                                  &aq_o, 0);
        } else {
            op_o = decl_exl3_proj(b, g.max_tok, g.n_embd, q_dim, g.dtype, wt_o, w.attn, w.h);
        }

        op_ar = decl_ar(b, g, w.h);
        op_post_norm = rw(b, RAD_OP(b, "rmsnorm",
                                    RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok),
                                               RAD_INT("n", g.n_embd), RAD_F64("eps", g.eps),
                                               RAD_F64("wadd", g.wadd), RAD_STR("dtype", g.dtype)),
                                    RAD_WEIGHTS(w_post_norm)),
                          { w.h }, { w.h });
        op_add = rw(b, RAD_OP(b, "add",
                              RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                         RAD_STR("dtype", g.dtype)),
                              RAD_NOWEIGHTS),
                    { w.x, w.h }, { w.x });

        if (!op_norm || !op_q || !op_k || !op_v || (use_valres && !op_valres) ||
            (use_gate && (!op_g || !op_sigmoid || !op_mul)) || !op_qnorm || !op_knorm ||
            !op_attn || !op_kv_store || !op_o || (g.world > 1 && !op_ar) || !op_post_norm ||
            !op_add)
            return RAD_E_INVAL;
        return RAD_OK;
    }

    void step(RadCtx* c, const RadBatch* batch, bool pend, bool defer) const {
        const RadKVGroupBatch* kvb = kv_batch(batch, kv);
        const int32_t* slot = kvb ? kvb->slot_mapping : nullptr;
        const int32_t* table = kvb ? kvb->block_table : nullptr;
        const int32_t* used = kvb ? kvb->seqused : nullptr;
        const int64_t T = batch->n_tok;

        const Exl3Aq* aqi = issue_in_norm(c, T, pend, op_add, op_addnorm, op_norm, aq_in, w.x, w.h,
                                          w_norm);
        issue_exl3_proj(c, op_q, T, wt_q, w.h, w.q, aqi);
        issue_exl3_proj(c, op_k, T, wt_k, w.h, w.k, aqi);
        if (use_valres) {
            RAD_ISSUE_N(c, op_valres, T, brows(w.vr_seed, T), brows(w.h, T), RAD_W(w_valres),
                        brows(w.vr, T));
            issue_exl3_proj(c, op_v, T, wt_v, w.vr, w.v, nullptr);
        } else {
            issue_exl3_proj(c, op_v, T, wt_v, w.h, w.v, aqi);
        }
        if (use_gate) issue_exl3_proj(c, op_g, T, wt_g, w.h, w.g, aqi);

        RAD_ISSUE_N(c, op_qnorm, T * g.n_head, brows(w.q, T), RAD_W(w_qn), brows(w.q, T));
        RAD_ISSUE_N(c, op_knorm, T * g.n_head_kv, brows(w.k, T), RAD_W(w_kn), brows(w.k, T));
        if (!full) {
            RAD_ISSUE(c, op_qrope, brows(w.q, T), rope_posmc(g, batch, T));
            RAD_ISSUE(c, op_krope, brows(w.k, T), rope_posmc(g, batch, T));
        }

        RAD_ISSUE(c, op_kv_store, brows(w.k, T), brows(w.v, T), praw(slot, RAD_I32, T),
                  kv_cache(kv, layer));
        RAD_ISSUE_N(c, op_attn, batch->max_q_len, brows(w.q, T), kv_cache(kv, layer),
                    praw2(table, RAD_I32, batch->n_seq, kvb ? kvb->block_table_pitch : 0),
                    praw(used, RAD_I32, batch->n_seq), RAD_NONE, RAD_NONE,
                    praw(batch->cu_seqlens, RAD_I32, batch->n_seq + 1), brows(w.attn, T));

        const Exl3Aq* aqo = nullptr;
        if (use_gate) {
            aqo = aq_o.issue(c, T);
            if (!aqo) {
                if (op_gate_act) {
                    RAD_ISSUE_N(c, op_gate_act, T * g.n_head, brows(w.g, T), brows(w.attn, T),
                                brows(w.attn, T));
                } else {
                    RAD_ISSUE_N(c, op_sigmoid, T * g.n_head, brows(w.g, T), brows(w.sig, T));
                    RAD_ISSUE(c, op_mul, brows(w.attn, T), brows(w.sig, T), brows(w.attn, T));
                }
            }
        }
        issue_exl3_proj(c, op_o, T, wt_o, w.attn, w.h, aqo);
        if (op_ar) RAD_ISSUE_N(c, op_ar, T * g.n_embd, brows(w.h, T), RAD_NONE);
        RAD_ISSUE(c, op_post_norm, brows(w.h, T), RAD_W(w_post_norm), brows(w.h, T));
        if (!defer) RAD_ISSUE(c, op_add, brows(w.x, T), brows(w.h, T), brows(w.x, T));
    }
};

/* ============================== MLP Sublayer ============================== */

struct MlpRicursive {
    struct Wire {
        rad_buf x = 0;
        rad_buf h = 0;
        rad_buf gate_up = 0;
        rad_buf ffn = 0;
        Exl3AqBuf* aq = nullptr;
    };

    Geom g{};
    Wire w{};
    double clamp_limit = 0.0;

    rad_weight w_norm = 0, w_post_norm = 0;
    Exl3DenseWeight wt_gate_up{}, wt_down{};
    Exl3Aq aq_in{}, aq_down{};

    rad_op op_norm = 0, op_addnorm = 0, op_gate_up = 0, op_act = 0;
    rad_op op_down = 0, op_ar = 0, op_post_norm = 0, op_add = 0;

    int declare(RadBuilder* b, Names& nm, const Geom& geom, const RicursiveSpec& s, int l,
                const Wire& wire, const char* pre) {
        g = geom;
        w = wire;
        clamp_limit = s.ffn_clamp;
        const auto grp = grp_layer(l);

        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.ffn_norm.weight", l),
                              nm.ckpt("%s.%d.pre_feedforward_layernorm.weight", pre, l)));
        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.ffn_post_norm.weight", l),
                              nm.ckpt("%s.%d.post_feedforward_layernorm.weight", pre, l)));
        RAD_ARCH_TRY(map_concat(b, nm.f("blk.%d.ffn_gate_up.weight", l),
                                { nm.ckpt("%s.%d.mlp.gate_proj.weight", pre, l),
                                  nm.ckpt("%s.%d.mlp.up_proj.weight", pre, l) },
                                0));
        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.ffn_down.weight", l),
                              nm.ckpt("%s.%d.mlp.down_proj.weight", pre, l)));

        w_norm = decl_w(b, nm.f("blk.%d.ffn_norm.weight", l), RAD_F32, { g.n_embd },
                        RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp);
        w_post_norm = decl_w(b, nm.f("blk.%d.ffn_post_norm.weight", l), RAD_F32, { g.n_embd },
                             RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp);
        if (!w_norm || !w_post_norm) return RAD_E_INVAL;

        const int64_t parts[2] = { g.n_ff, g.n_ff };
        RAD_ARCH_TRY(decl_exl3_weight(b, nm.f("blk.%d.ffn_gate_up.weight", l), 2 * g.n_ff,
                                      g.n_embd, RAD_SHARD_ROW, grp, 2, parts, &wt_gate_up,
                                      g.world));
        RAD_ARCH_TRY(decl_exl3_weight(b, nm.f("blk.%d.ffn_down.weight", l), g.n_embd, g.n_ff,
                                      RAD_SHARD_COL, grp, 0, nullptr, &wt_down, g.world));

        op_norm = rw(b, RAD_OP(b, "rmsnorm",
                               RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                          RAD_F64("eps", g.eps), RAD_F64("wadd", g.wadd),
                                          RAD_STR("dtype", g.dtype)),
                               RAD_WEIGHTS(w_norm)),
                     { w.x }, { w.h });
        op_addnorm = decl_addnorm(b, g, g.wadd, w_norm, w.x, w.h);

        RAD_ARCH_TRY(aq_in.declare(b, g.max_tok, g.n_embd, "rmsnorm", g.eps, g.wadd, g.act_dtype,
                                   { &wt_gate_up }, w.aq, w.x, 0, w_norm, 0));
        if (aq_in.op && exl3_fuse_on(EXL3_FUSE_ADDNORM)) aq_in.declare_res(b, w.h);

        op_gate_up = decl_exl3_proj(b, g.max_tok, 2 * g.n_ff, g.n_embd, g.dtype, wt_gate_up, w.h,
                                    w.gate_up, &aq_in, 0);

        if (clamp_limit > 0.0) {
            /* exl3i_actq has no clamped silu_mul mode, so never attach aq_down when clamping. */
            op_act = rw(b, RAD_OP(b, "swiglu_clamped",
                                  RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_ff),
                                             RAD_F64("limit", clamp_limit),
                                             RAD_STR("dtype", g.dtype)),
                                  RAD_NOWEIGHTS),
                        { w.gate_up }, { w.ffn });
            op_down = decl_exl3_proj(b, g.max_tok, g.n_embd, g.n_ff, g.dtype, wt_down, w.ffn, w.h);
        } else {
            op_act = rw(b, RAD_OP(b, "silu_mul",
                                  RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_ff),
                                             RAD_STR("dtype", g.dtype)),
                                  RAD_NOWEIGHTS),
                        { w.gate_up }, { w.ffn });
            RAD_ARCH_TRY(aq_down.declare(b, g.max_tok, g.n_ff, "silu_mul", 0.0, 0.0, g.act_dtype,
                                         { &wt_down }, w.aq, w.gate_up, 0, 0, 0));
            op_down = decl_exl3_proj(b, g.max_tok, g.n_embd, g.n_ff, g.dtype, wt_down, w.ffn, w.h,
                                     &aq_down, 0);
        }

        op_ar = decl_ar(b, g, w.h);
        op_post_norm = rw(b, RAD_OP(b, "rmsnorm",
                                    RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok),
                                               RAD_INT("n", g.n_embd), RAD_F64("eps", g.eps),
                                               RAD_F64("wadd", g.wadd), RAD_STR("dtype", g.dtype)),
                                    RAD_WEIGHTS(w_post_norm)),
                          { w.h }, { w.h });
        op_add = rw(b, RAD_OP(b, "add",
                              RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                         RAD_STR("dtype", g.dtype)),
                              RAD_NOWEIGHTS),
                    { w.x, w.h }, { w.x });

        if (!op_norm || !op_gate_up || !op_act || !op_down || (g.world > 1 && !op_ar) ||
            !op_post_norm || !op_add)
            return RAD_E_INVAL;
        return RAD_OK;
    }

    void step(RadCtx* c, int64_t T, bool pend, bool defer) const {
        const Exl3Aq* aqi = issue_in_norm(c, T, pend, op_add, op_addnorm, op_norm, aq_in, w.x, w.h,
                                          w_norm);
        issue_exl3_proj(c, op_gate_up, T, wt_gate_up, w.h, w.gate_up, aqi);
        const Exl3Aq* aqd = clamp_limit > 0.0 ? nullptr : aq_down.issue(c, T);
        if (!aqd) RAD_ISSUE_N(c, op_act, T, brows(w.gate_up, T), brows(w.ffn, T));
        issue_exl3_proj(c, op_down, T, wt_down, w.ffn, w.h, aqd);
        if (op_ar) RAD_ISSUE_N(c, op_ar, T * g.n_embd, brows(w.h, T), RAD_NONE);
        RAD_ISSUE(c, op_post_norm, brows(w.h, T), RAD_W(w_post_norm), brows(w.h, T));
        if (!defer) RAD_ISSUE(c, op_add, brows(w.x, T), brows(w.h, T), brows(w.x, T));
    }
};

/* ============================== Model & DFlash2 ============================== */

struct Layer {
    AttnRicursive attn{};
    MlpRicursive mlp{};
    HcProject proj{};
};

struct Model {
    Names nm{};
    Geom g{};
    RicursiveSpec s{};
    std::vector<Layer> layers;

    rad_kvgroup kv_swa = 0, kv_full = 0;
    rad_buf b_x = 0, b_vr_seed = 0, b_vr = 0, b_h = 0, b_proj_on = 0;
    rad_buf b_q = 0, b_k = 0, b_v = 0, b_g = 0, b_sig = 0, b_attn = 0;
    rad_buf b_gate_up = 0, b_ffn = 0, b_hout = 0, b_logits = 0;
    Exl3AqBuf aq{};

    rad_weight w_tok = 0, w_out_norm = 0;
    Exl3DenseWeight wt_head{};
    rad_op op_embed = 0, op_embed_ar = 0, op_vr_seed = 0;
    rad_op op_final_norm = 0, op_final_addnorm = 0, op_final_add = 0;
    rad_op op_gather = 0, op_logits = 0;
    bool defer_add = false;

    enum { MAX_TAPS = 8 };
    int n_taps = 0;
    int tap_layer[MAX_TAPS] = {};
    rad_buf b_dfsrc = 0;
    rad_op op_tap = 0;
    bool have_df = false;
    rad_kvgroup kv_draft = 0;
    Dflash2Ricursive df{};
    Dflash2Ricursive::Wire dfw{};
};

static std::unique_ptr<Model> g_models[MAX_SLOTS];
static thread_local std::unique_ptr<Model> g_probe_model;

static int declare_dflash2(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx,
                           Model& m, int base_layer) {
    Names& nm = m.nm;
    Geom dg{};
    RAD_ARCH_TRY(drafter_geom(dg, m.g, meta, "DFlash2", /*kv_repl_ok=*/true));
    if (dg.n_layer <= 0 || dg.n_layer > Dflash2Ricursive::MAX_LAYERS) {
        fprintf(stderr, "radiance: ricursive_exl3: DFlash2 has %lld layers; supports 1..%d\n",
                (long long)dg.n_layer, Dflash2Ricursive::MAX_LAYERS);
        return RAD_E_UNSUPPORTED;
    }

    Dflash2Ricursive::Config dc{};
    dc.short_block = 1;
    dc.prefetch    = 0;
    dc.n_taps      = m.n_taps;
    dc.block       = ctx->max_spec + 1;
    {
        const char* cks = meta_val(meta, "draft.dflash_config.conv_kernel_size");
        if (cks && *cks && std::strcmp(cks, "null") != 0) {
            if (!parse_strict_i64(cks, &dc.taps)) {
                fprintf(stderr, "radiance: ricursive_exl3: draft.dflash_config.conv_kernel_size "
                                "is '%s': must be an integer\n", cks);
                return RAD_E_INVAL;
            }
        } else {
            dc.taps = 4;
        }
        if (dc.taps <= 0) {
            fprintf(stderr, "radiance: ricursive_exl3: draft.dflash_config.conv_kernel_size "
                            "%lld must be > 0\n", (long long)dc.taps);
            return RAD_E_INVAL;
        }
        if (dc.taps != 4) {
            fprintf(stderr, "radiance: ricursive_exl3: draft.dflash_config.conv_kernel_size "
                            "%lld is unsupported; requires 4\n", (long long)dc.taps);
            return RAD_E_UNSUPPORTED;
        }
    }
    {
        const char* cgs = meta_val(meta, "draft.dflash_config.conv_group_size");
        if (cgs && *cgs && std::strcmp(cgs, "null") != 0) {
            if (!parse_strict_i64(cgs, &dc.group)) {
                fprintf(stderr, "radiance: ricursive_exl3: draft.dflash_config.conv_group_size "
                                "is '%s': must be an integer\n", cgs);
                return RAD_E_INVAL;
            }
        } else {
            dc.group = 16;
        }
        if (dc.group <= 0 || dg.n_embd % dc.group != 0) {
            fprintf(stderr, "radiance: ricursive_exl3: draft.dflash_config.conv_group_size "
                            "%lld is invalid for hidden_size %lld\n",
                    (long long)dc.group, (long long)dg.n_embd);
            return RAD_E_INVAL;
        }
        if (dc.group != 16) {
            fprintf(stderr, "radiance: ricursive_exl3: draft.dflash_config.conv_group_size "
                            "%lld is unsupported; requires 16\n", (long long)dc.group);
            return RAD_E_UNSUPPORTED;
        }
    }
    dc.sel_rank    = rad_meta_geti(meta, "draft.dflash_config.selector_rank", 256);
    dc.sel_topk    = rad_meta_geti(meta, "draft.dflash_config.selector_top_k", 32);
    dc.causal      = meta_text_getb(meta, "is_causal", false, "draft.") ? 1 : 0;
    dc.tree        = false;
    dc.window      = 0; /* Dedicated RAD_KV_FULL drafter KV group keeps full context. */
    dc.escale      = rad_meta_getf(meta, "draft.dflash_config.input_embedding_scale", 1.0);
    dc.omul        = rad_meta_getf(meta, "draft.dflash_config.output_multiplier", 1.0);
    dc.scap        = rad_meta_getf(meta, "draft.dflash_config.final_logit_softcapping", 0.0);

    if (dc.sel_rank <= 0 || dc.sel_topk <= 0) {
        fprintf(stderr, "radiance: ricursive_exl3: invalid DFlash2 selector geometry (rank %lld, "
                        "top_k %lld)\n", (long long)dc.sel_rank, (long long)dc.sel_topk);
        return RAD_E_INVAL;
    }
    int64_t trained = 0;
    RAD_ARCH_TRY(read_dflash_trained_block(meta, &trained));
    if (dc.block < 2 || (dc.block & (dc.block - 1))) {
        fprintf(stderr, "radiance: ricursive_exl3: DFlash2 block_size %lld (max_spec %d) must be "
                        "a power of two >= 2\n", (long long)dc.block, ctx->max_spec);
        return RAD_E_UNSUPPORTED;
    }
    if (trained > 0 && trained != dc.block) {
        rad_note(b, "DFlash2 was trained at block_size %lld (%lld drafts) and runs at %lld",
                 (long long)trained, (long long)(trained - 1), (long long)dc.block);
    }
    if (dc.omul != 1.0 || dc.scap != 0.0) {
        fprintf(stderr, "radiance: ricursive_exl3: DFlash2 output_multiplier %g or softcap %g is "
                        "unsupported\n", dc.omul, dc.scap);
        return RAD_E_UNSUPPORTED;
    }

    const int64_t d_swa_win = meta_text_geti(meta, "sliding_window", 4096, "draft.");
    const char* dlt = meta_text_gets(meta, "layer_types", nullptr, "draft.");
    std::vector<int> d_is_full;
    if (dlt && *dlt) {
        RAD_ARCH_TRY(parse_layer_kinds("ricursive.draft", dlt, {"full_attention"},
                                       "sliding_attention", &d_is_full));
        if ((int64_t)d_is_full.size() != dg.n_layer) {
            fprintf(stderr, "radiance: ricursive_exl3: draft.layer_types names %zu layers, "
                            "drafter has %lld\n", d_is_full.size(), (long long)dg.n_layer);
            return RAD_E_INVAL;
        }
    } else if (meta_text_getb(meta, "use_sliding_window", false, "draft.")) {
        d_is_full.assign((size_t)dg.n_layer, 0);
    } else {
        d_is_full.assign((size_t)dg.n_layer, 1);
    }
    for (int64_t i = 0; i < dg.n_layer; ++i) {
        if (!d_is_full[(size_t)i] && d_swa_win <= 0) {
            fprintf(stderr, "radiance: ricursive_exl3: draft.sliding_window %lld must be > 0\n",
                    (long long)d_swa_win);
            return RAD_E_INVAL;
        }
        dc.layer_window[i] = d_is_full[(size_t)i] ? 0 : d_swa_win;
    }

    const char* nrl = meta_text_gets(meta, "no_rope_layers", nullptr, "draft.");
    if (nrl && *nrl && std::strcmp(nrl, "null") != 0) {
        int ids[Dflash2Ricursive::MAX_LAYERS] = {};
        int n_nr = 0;
        RAD_ARCH_TRY(parse_strict_layer_ids("draft.no_rope_layers", nrl, dg.n_layer, ids,
                                            Dflash2Ricursive::MAX_LAYERS, &n_nr));
        if (n_nr <= 0) {
            fprintf(stderr, "radiance: ricursive_exl3: draft.no_rope_layers yields no valid "
                            "layer IDs\n");
            return RAD_E_INVAL;
        }
        for (int i = 0; i < n_nr; ++i) dc.no_rope[ids[i]] = true;
    } else {
        for (int64_t i = 0; i < dg.n_layer; ++i) dc.no_rope[i] = (d_is_full[(size_t)i] != 0);
    }

    /* Dedicated RAD_KV_FULL (window = 0) group so full_attention drafter layers keep full ctx. */
    RAD_ARCH_TRY(drafter_kv_group(b, nm, ctx, dg, 0, base_layer, &m.kv_draft));

    const int64_t qd  = dg.n_head * dg.head_dim;
    const int64_t kvd = dg.n_head_kv * dg.head_dim;
    int64_t qr = dg.max_seqs * dc.block;
    if (qr > dg.max_tok) qr = dg.max_tok;
    const int64_t sr   = dg.max_seqs * dc.steps();
    const int64_t spad = ((sr + 15) / 16) * 16;

    Dflash2Ricursive::Wire& dw = m.dfw;
    dw.src     = m.b_dfsrc;
    dw.c       = decl_b(b, nm.f("df_c"),       dg.act_dtype, { dg.max_tok, dg.n_embd });
    dw.ck      = decl_b(b, nm.f("df_ck"),      dg.act_dtype, { dg.max_tok, kvd });
    dw.cv      = decl_b(b, nm.f("df_cv"),      dg.act_dtype, { dg.max_tok, kvd });
    dw.x       = decl_b(b, nm.f("df_x"),       dg.act_dtype, { qr, dg.n_embd });
    dw.h       = decl_b(b, nm.f("df_h"),       dg.act_dtype, { qr, dg.n_embd });
    dw.h2      = decl_b(b, nm.f("df_h2"),      dg.act_dtype, { qr, dg.n_embd });
    dw.coef    = decl_b(b, nm.f("df_coef"),    dg.act_dtype, { qr, dc.coef_dim(dg.n_embd) });
    dw.q       = decl_b(b, nm.f("df_q"),       dg.act_dtype, { qr, qd });
    dw.k       = decl_b(b, nm.f("df_k"),       dg.act_dtype, { qr, kvd });
    dw.v       = decl_b(b, nm.f("df_v"),       dg.act_dtype, { qr, kvd });
    dw.attn    = decl_b(b, nm.f("df_attn"),    dg.act_dtype, { qr, qd });
    dw.gate_up = decl_b(b, nm.f("df_gate_up"), dg.act_dtype, { qr, 2 * dg.n_ff });
    dw.ffn     = decl_b(b, nm.f("df_ffn"),     dg.act_dtype, { qr, dg.n_ff });

    RAD_ARCH_TRY(Dflash2Ricursive::probe_i8(b, nm, "draft", &dc.act_i8, &dc.act_g8));
    dc.fc_mapped = true;
    const uint32_t dqt = dc.act_i8 ? RAD_I8 : RAD_F8E4M3;
    const int64_t  dqg = dc.act_i8 ? dc.act_g8 : (int64_t)RAD_SCALE_GROUP;
    if (dc.act_i8 && ((dc.n_taps * dg.n_embd) % dqg || dg.n_embd % dqg || qd % dqg ||
                      dg.n_ff % dqg)) {
        fprintf(stderr, "radiance: ricursive_exl3: rotated int8 DFlash2 requires widths in "
                        "%lld-column groups\n", (long long)dqg);
        return RAD_E_INVAL;
    }
    auto dqs = [&](int64_t n) { return (n + dqg - 1) / dqg; };
    dw.srcq  = decl_b(b, nm.f("df_srcq"), dqt,     { dg.max_tok, dc.n_taps * dg.n_embd });
    dw.srcs  = decl_b(b, nm.f("df_srcs"), RAD_F32, { dg.max_tok, dqs(dc.n_taps * dg.n_embd) });
    dw.cq    = decl_b(b, nm.f("df_cq"),   dqt,     { dg.max_tok, dg.n_embd });
    dw.cs    = decl_b(b, nm.f("df_cs"),   RAD_F32, { dg.max_tok, dqs(dg.n_embd) });
    dw.h2q   = decl_b(b, nm.f("df_h2q"),  dqt,     { qr, dg.n_embd });
    dw.h2s   = decl_b(b, nm.f("df_h2s"),  RAD_F32, { qr, dqs(dg.n_embd) });
    dw.atq   = decl_b(b, nm.f("df_atq"),  dqt,     { qr, qd });
    dw.ats   = decl_b(b, nm.f("df_ats"),  RAD_F32, { qr, dqs(qd) });
    dw.ffq   = decl_b(b, nm.f("df_ffq"),  dqt,     { qr, dg.n_ff });
    dw.ffs   = decl_b(b, nm.f("df_ffs"),  RAD_F32, { qr, dqs(dg.n_ff) });
    dw.sel_h = decl_b(b, nm.f("df_selh"), dg.act_dtype, { sr, dg.n_embd });
    dw.hp    = decl_b(b, nm.f("df_hp"),   dg.act_dtype, { sr, dc.sel_rank });
    dw.dq    = decl_b(b, nm.f("df_dq"),   RAD_I8,       { sr, dg.n_embd });
    dw.ds    = decl_b(b, nm.f("df_ds"),   RAD_F32,      { sr, 1 });
    dw.dsum  = decl_b(b, nm.f("df_dsum"), RAD_F32,      { dg.n_embd / 128, spad });
    dw.dlog  = decl_b(b, nm.f("df_dlog"), dg.act_dtype, { sr, Dflash2Ricursive::head_rows(dg) });

    {
        const char* rn = nm.f("dflash.rerank_head.weight");
        RAD_ARCH_TRY(map_copy(b, rn, nm.ckpt("lm_head.weight")));
        const uint32_t hd = weight_codes_dtype(b, rn, RAD_BF16);
        if ((hd == RAD_F8E4M3 || hd == RAD_I8) &&
            (Dflash2Ricursive::head_sharded(dg) || dg.world <= 1)) {
            m.df.w_lm = decl_w(b, rn, hd, { dg.n_vocab, dg.n_embd }, RAD_ACCESS_VOCAB,
                               RAD_SHARD_ROW, grp_model());
            if (!m.df.w_lm) return RAD_E_INVAL;
            m.df.top_w = Dflash2Ricursive::kRerankR;
        }
    }
    const bool dh_shard = Dflash2Ricursive::head_sharded(dg);
    if (!m.df.w_lm && m.wt_head.is_exl3i && !m.wt_head.replicated &&
        (dh_shard || dg.world <= 1) && rad_op_declared(b, EXL3I_OP_RERANK)) {
        if (!exl3_test_pins().rerank_off) {
            const rad_weight hw[3] = { m.wt_head.w_codes, m.wt_head.w_suh, m.wt_head.w_svh };
            RadParam rp[7] = { RAD_RANGE("M", 1, sr), RAD_INT("R", Dflash2Ricursive::kRerankR),
                               RAD_INT("N", m.g.n_vocab), RAD_INT("K", m.g.n_embd),
                               RAD_STR("rate", m.wt_head.rate),
                               RAD_STR("codebook", m.wt_head.cb_name),
                               RAD_INT("vocab_off", m.g.vocab_off) };
            const int n_rp = dh_shard ? 7 : 6;
            const rad_op o = rad_decl_op(b, EXL3I_OP_RERANK, rp, n_rp, hw, 3);
            if (o && rad_op_resolved(b, o)) {
                m.df.op_rr_ext = o;
                for (int i = 0; i < 3; ++i) m.df.rr_w[i] = hw[i];
                m.df.top_w = Dflash2Ricursive::kRerankR;
            }
        }
    }

    const int64_t tw = m.df.w_lm || m.df.op_rr_ext ? m.df.top_w : dc.sel_topk;
    dw.cand   = decl_b(b, nm.f("df_cand"),       RAD_I32, { sr, tw });
    dw.unary  = decl_b(b, nm.f("df_unary"),      RAD_F32, { sr, tw });
    if (dh_shard) {
        dw.dpair = decl_b(b, nm.f("df_dpair"), RAD_F32, { sr, tw, 2 });
        dw.dgath = decl_b(b, nm.f("df_dgath"), RAD_F32, { sr, (int64_t)dg.world * tw, 2 });
    }
    if (m.df.op_rr_ext) {
        const rad_buf rd[2] = { dw.sel_h, dw.cand };
        const rad_buf wr[3] = { dw.cand, dw.unary, dw.dpair };
        rad_op_reads(b, m.df.op_rr_ext, rd, 2);
        rad_op_writes(b, m.df.op_rr_ext, wr, dh_shard ? 3 : 2);
    }
    dw.tokens = decl_b(b, nm.f("dflash_tokens"), RAD_I32, { dg.max_seqs, dc.steps() });
    if (!dw.c || !dw.ck || !dw.cv || !dw.x || !dw.h || !dw.h2 || !dw.coef || !dw.q || !dw.k ||
        !dw.v || !dw.attn || !dw.gate_up || !dw.ffn || !dw.srcq || !dw.srcs || !dw.cq || !dw.cs ||
        !dw.h2q || !dw.h2s || !dw.atq || !dw.ats || !dw.ffq || !dw.ffs || !dw.sel_h || !dw.hp ||
        !dw.dq || !dw.ds || !dw.dsum || !dw.dlog || !dw.cand || !dw.unary ||
        (dh_shard && (!dw.dpair || !dw.dgath)) || !dw.tokens)
        return RAD_E_INVAL;

    RAD_ARCH_TRY(m.df.declare(b, nm, dg, dc, base_layer, m.kv_draft, m.w_tok, "draft",
                              nm.ckpt("lm_head.weight"), dw));
    m.have_df = true;

    RadDrafterDecl drf{};
    drf.name           = "dflash2";
    drf.kind           = RAD_DRAFT_BLOCK;
    drf.depth          = ctx->max_spec;
    drf.block          = dc.block;
    drf.proposal       = dw.tokens;
    drf.proposal_pitch = dc.steps();
    drf.window         = 0;
    drf.mask_token     = (int32_t)rad_meta_geti(meta, "draft.dflash_config.mask_token_id",
                                                rad_meta_geti(meta, "draft.mask_token_id", -1));
    if (drf.mask_token < 0) {
        fprintf(stderr, "radiance: ricursive_exl3: DFlash2 checkpoint lacks mask_token_id\n");
        return RAD_E_FORMAT;
    }
    RAD_ARCH_TRY(rad_declare_drafter(b, &drf));
    if (m.df.block_lo > 0) RAD_ARCH_TRY(rad_drafter_short_block(b, m.df.block_lo));

    rad_note(b, "DFlash2 drafter: %lld layers at %d..%d, %lld heads / %lld kv x %lld, "
                "taps %lld group %lld, block %lld, escale %g",
             (long long)dg.n_layer, base_layer, base_layer + (int)dg.n_layer - 1,
             (long long)dg.n_head, (long long)dg.n_head_kv, (long long)dg.head_dim,
             (long long)dc.taps, (long long)dc.group, (long long)dc.block, dc.escale);
    return RAD_OK;
}

static int probe(const RadModelMeta* meta, RadArchProbe* out) {
    if (!meta || !out) return RAD_E_INVAL;
    out->shape_probe_ok = 1;
    out->chain_pays = RAD_CHAIN_ALWAYS;
    out->control_vector_ok = 1;
    if (dflash_kind(meta) == 2) {
        int64_t bs = 0;
        RAD_ARCH_TRY(read_dflash_trained_block(meta, &bs));
        out->draft_depth = bs > 1 ? (int)(bs - 1) : 15;
        out->draft_depth_fixed = 1;
    }
    return RAD_OK;
}

static const RadChatFormat* chat_format(const RadModelMeta*) {
    return nullptr;
}

static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    if (!b || !meta || !ctx || ctx->rank < 0 || ctx->rank >= MAX_RANKS) return RAD_E_INVAL;
    const int slot = rad_build_slot(ctx);
    if (!ctx->shape_probe && (slot < 0 || slot >= MAX_SLOTS)) return RAD_E_INVAL;

    auto& holder = ctx->shape_probe ? g_probe_model : g_models[slot];
    holder = std::make_unique<Model>();
    struct ProbeReset {
        std::unique_ptr<Model>* ptr = nullptr;
        ~ProbeReset() {
            if (ptr) ptr->reset();
        }
    } probe_reset{ ctx->shape_probe ? &g_probe_model : nullptr };

    Exl3ActScope act_scope(meta, "ricursive_exl3");
    Model& m = *holder;
    Geom& g = m.g;
    RicursiveSpec& s = m.s;
    m.nm = Names(ctx->scope);
    Names& nm = m.nm;

    const int world = ctx->world_size ? ctx->world_size : 1;
    if (world != 1 && world != 2 && world != 4) {
        fprintf(stderr, "radiance: ricursive_exl3: --tp %d is unsupported; supports 1, 2 or 4 "
                        "ranks\n", world);
        return RAD_E_UNSUPPORTED;
    }

    RAD_ARCH_TRY(read_spec(meta, s));
    RAD_ARCH_TRY(geom_from(g, meta, ctx, "bf16", RAD_BF16));
    g.wadd = 0.0f;
    g.wadd_qk = 0.0f;
    RAD_ARCH_TRY(yarn_from(g, meta, "", g.head_dim));

    if (g.n_vocab_all % g.world != 0) {
        fprintf(stderr, "radiance: ricursive_exl3: vocab_size %lld is not divisible by %d ranks\n",
                (long long)g.n_vocab_all, g.world);
        return RAD_E_UNSUPPORTED;
    }
    if (g.n_embd % 128 != 0 || g.q_dim() % 128 != 0 || g.kv_dim() % 128 != 0 ||
        g.n_ff % 128 != 0 || g.n_vocab % 128 != 0) {
        fprintf(stderr, "radiance: ricursive_exl3: per-rank n_embd %lld, q_dim %lld, kv_dim %lld, "
                        "n_ff %lld, n_vocab %lld must be multiples of 128\n",
                (long long)g.n_embd, (long long)g.q_dim(), (long long)g.kv_dim(),
                (long long)g.n_ff, (long long)g.n_vocab);
        return RAD_E_SHAPE;
    }

    /* KV cache groups: sliding_attention in RAD_KV_WINDOW and full_attention in RAD_KV_FULL. */
    {
        bool any_swa = false, any_full = false;
        for (int f : s.is_full) {
            any_swa = any_swa || (f == 0);
            any_full = any_full || (f != 0);
        }
        const uint32_t kvdt = rad_kv_cache_dtype(ctx, RAD_BF16);
        g.kv_dtype = rad_dtype_name(kvdt);
        if (any_swa) {
            RadKVGroupDecl sd{};
            sd.kind = RAD_KV_WINDOW;
            sd.dtype = kvdt;
            sd.window = s.sliding_window;
            sd.n_head_kv = g.n_head_kv;
            sd.head_dim = g.head_dim;
            m.kv_swa = rad_decl_kv_group(b, nm.f("kv_swa"), &sd);
            if (!m.kv_swa) return RAD_E_INVAL;
        }
        if (any_full) {
            RadKVGroupDecl fd{};
            fd.kind = RAD_KV_FULL;
            fd.dtype = kvdt;
            fd.window = 0;
            fd.n_head_kv = g.n_head_kv;
            fd.head_dim = g.head_dim;
            m.kv_full = rad_decl_kv_group(b, nm.f("kv_full"), &fd);
            if (!m.kv_full) return RAD_E_INVAL;
        }
    }

    const int64_t T = g.max_tok, E = g.n_embd, q_dim = g.q_dim(), kv_dim = g.kv_dim();
    auto bf = [&](const char* n, std::initializer_list<int64_t> shp) {
        return decl_b(b, nm.f("%s", n), RAD_BF16, shp);
    };

    m.b_x       = bf("residual", { T, E });
    m.b_h       = bf("normed", { T, E });
    m.b_proj_on = HcProject::declare_mask(b, nm.f("projection_on"), g, ctx->cvec);
    m.b_q       = bf("attn_q", { T, q_dim });
    m.b_k       = bf("attn_k", { T, kv_dim });
    m.b_v       = bf("attn_v", { T, kv_dim });
    m.b_attn    = bf("attn_out", { T, q_dim });
    m.b_gate_up = bf("mlp_gate_up", { T, 2 * g.n_ff });
    m.b_ffn     = bf("ffn", { T, g.n_ff });
    m.b_hout    = bf("logit_input", { g.max_logit_rows, E });
    if (s.use_valres) {
        m.b_vr_seed = bf("valres_seed", { T, E });
        m.b_vr      = bf("valres_in", { T, E });
    }
    if (s.use_gated_attention) {
        m.b_g   = bf("attn_g", { T, q_dim });
        m.b_sig = bf("attn_sig", { T, q_dim });
    }
    if (!m.b_x || !m.b_h || !m.b_q || !m.b_k || !m.b_v || !m.b_attn || !m.b_gate_up || !m.b_ffn ||
        !m.b_hout || (s.use_valres && (!m.b_vr_seed || !m.b_vr)) ||
        (s.use_gated_attention && (!m.b_g || !m.b_sig)))
        return RAD_E_INVAL;

    const int in_planes = s.use_valres ? (s.use_gated_attention ? 3 : 2)
                                       : (s.use_gated_attention ? 4 : 3);
    m.aq.name     = nm.f("aq");
    m.aq.rows     = T;
    m.aq.width    = exl3_aq_row_width({ { E, in_planes }, { q_dim, 1 }, { g.n_ff, 1 } });
    m.aq.name_xb  = nm.f("aq_xb");
    m.aq.rows_xb  = std::min<int64_t>(T, EXL3I_AQ_XB_ISSUE_ROWS);
    m.aq.width_xb = exl3_aq_xb_row_width({ { E, in_planes }, { q_dim, 1 }, { g.n_ff, 1 } });

    RAD_ARCH_TRY(map_copy(b, nm.f("token_embd.weight"), nm.ckpt("model.embed_tokens.weight")));
    RAD_ARCH_TRY(check_not_exl3i(b, nm.f("token_embd.weight")));
    RAD_ARCH_TRY(map_copy(b, nm.f("output_norm.weight"), nm.ckpt("model.norm.weight")));
    RAD_ARCH_TRY(map_copy(b, nm.f("output.weight"), nm.ckpt("lm_head.weight")));

    m.w_tok = decl_w(b, nm.f("token_embd.weight"), RAD_BF16, { g.n_vocab, E },
                     RAD_ACCESS_VOCAB, RAD_SHARD_ROW, grp_model());
    m.w_out_norm = decl_w(b, nm.f("output_norm.weight"), RAD_F32, { E }, RAD_ACCESS_PER_TOKEN,
                          RAD_SHARD_NONE, grp_model());
    if (!m.w_tok || !m.w_out_norm) return RAD_E_INVAL;

    RAD_ARCH_TRY(decl_exl3_weight(b, nm.f("output.weight"), g.n_vocab, E, RAD_SHARD_ROW,
                                  grp_model(), 0, nullptr, &m.wt_head, world));
    const int64_t head_vocab = m.wt_head.replicated ? g.n_vocab_all : g.n_vocab;
    m.b_logits = decl_b(b, nm.f("logits"), RAD_F32, { g.max_logit_rows, head_vocab });
    if (!m.b_logits) return RAD_E_INVAL;
    RAD_ARCH_TRY(rad_declare_logits(b, m.b_logits));

    if (s.embed_scale != 1.0) {
        m.op_embed = rw(b, RAD_OP(b, "embed_lookup",
                                  RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n_embd", E),
                                             RAD_INT("n_vocab", g.n_vocab),
                                             RAD_STR("dtype", g.dtype),
                                             RAD_INT("vocab_offset", g.vocab_off),
                                             RAD_F64("mult", s.embed_scale)),
                                  RAD_WEIGHTS(m.w_tok)),
                        {}, { m.b_x });
    } else {
        m.op_embed = rw(b, RAD_OP(b, "embed_lookup",
                                  RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n_embd", E),
                                             RAD_INT("n_vocab", g.n_vocab),
                                             RAD_STR("dtype", g.dtype),
                                             RAD_INT("vocab_offset", g.vocab_off)),
                                  RAD_WEIGHTS(m.w_tok)),
                        {}, { m.b_x });
    }
    m.op_embed_ar = decl_ar(b, g, m.b_x, /*exact=*/true);
    if (s.use_valres) m.op_vr_seed = cast_op(b, T, E, g.dtype, g.dtype, m.b_x, m.b_vr_seed);
    if (!m.op_embed || (world > 1 && !m.op_embed_ar) || (s.use_valres && !m.op_vr_seed))
        return RAD_E_INVAL;

    if (ctx->max_spec > 0 && dflash_kind(meta) == 2) {
        const char* key = "draft.dflash_config.target_layer_ids";
        const char* tids = rad_meta_gets(meta, key, nullptr);
        if (!tids) {
            key = "draft.target_layer_ids";
            tids = rad_meta_gets(meta, key, nullptr);
        }
        if (!tids || !*tids) {
            fprintf(stderr, "radiance: ricursive_exl3: DFlash2 drafter lacks "
                            "draft.dflash_config.target_layer_ids\n");
            return RAD_E_INVAL;
        }
        RAD_ARCH_TRY(parse_strict_layer_ids(key, tids, g.n_layer, m.tap_layer,
                                            Model::MAX_TAPS, &m.n_taps));
        if (m.n_taps <= 0) {
            fprintf(stderr, "radiance: ricursive_exl3: %s yields no valid layer IDs\n", key);
            return RAD_E_INVAL;
        }
        m.b_dfsrc = decl_b(b, nm.f("dflash_src"), RAD_BF16, { T, (int64_t)m.n_taps * E });
        m.op_tap = cast_op(b, T, E, g.dtype, g.dtype, m.b_x, m.b_dfsrc);
        if (!m.b_dfsrc || !m.op_tap) return RAD_E_INVAL;
    }

    AttnRicursive::Wire aw{};
    aw.x = m.b_x;
    aw.h = m.b_h;
    aw.vr_seed = m.b_vr_seed;
    aw.vr = m.b_vr;
    aw.q = m.b_q;
    aw.k = m.b_k;
    aw.v = m.b_v;
    aw.g = m.b_g;
    aw.sig = m.b_sig;
    aw.attn = m.b_attn;
    aw.aq = &m.aq;

    MlpRicursive::Wire mw{};
    mw.x = m.b_x;
    mw.h = m.b_h;
    mw.gate_up = m.b_gate_up;
    mw.ffn = m.b_ffn;
    mw.aq = &m.aq;

    m.layers.resize((size_t)g.n_layer);
    for (int l = 0; l < (int)g.n_layer; ++l) {
        Layer& lay = m.layers[(size_t)l];
        const rad_kvgroup kv = s.is_full[(size_t)l] ? m.kv_full : m.kv_swa;
        RAD_ARCH_TRY(lay.attn.declare(b, nm, g, s, l, kv, aw, "model.layers"));
        RAD_ARCH_TRY(lay.mlp.declare(b, nm, g, s, l, mw, "model.layers"));
        RAD_ARCH_TRY(lay.proj.declare(b, nm.f("blk.%d.proj", l), g, l, ctx->cvec,
                                      m.b_proj_on, m.b_x, 1));
    }

    m.defer_add = exl3_fuse_on(EXL3_FUSE_ADDNORM) && rad_op_declared(b, "add_rmsnorm");
    m.op_final_norm = rw(b, RAD_OP(b, "rmsnorm",
                                   RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", E),
                                              RAD_F64("eps", g.eps), RAD_F64("wadd", g.wadd),
                                              RAD_STR("dtype", g.dtype)),
                                   RAD_WEIGHTS(m.w_out_norm)),
                         { m.b_x }, { m.b_h });
    m.op_final_addnorm = decl_addnorm(b, g, g.wadd, m.w_out_norm, m.b_x, m.b_h);
    if (m.defer_add) {
        m.op_final_add = rw(b, RAD_OP(b, "add",
                                      RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", E),
                                                 RAD_STR("dtype", g.dtype)),
                                      RAD_NOWEIGHTS),
                            { m.b_x, m.b_h }, { m.b_x });
    }
    m.op_gather = rw(b, RAD_OP(b, "gather_rows",
                               RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows), RAD_INT("n", E),
                                          RAD_STR("dtype", g.dtype)),
                               RAD_NOWEIGHTS),
                     { m.b_h }, { m.b_hout });
    if (m.wt_head.is_exl3) {
        m.op_logits = decl_exl3_proj(b, g.max_logit_rows, head_vocab, E, g.dtype, m.wt_head,
                                     m.b_hout, m.b_logits);
    } else {
        m.op_logits = rw(b, RAD_OP(b, "logits_gemm",
                                   RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows),
                                              RAD_INT("n_vocab", g.n_vocab), RAD_INT("n_embd", E),
                                              RAD_STR("dtype", g.dtype)),
                                   RAD_WEIGHTS(m.wt_head.w_bf16)),
                         { m.b_hout }, { m.b_logits });
    }
    if (!m.op_final_norm || (m.defer_add && !m.op_final_add) || !m.op_gather || !m.op_logits)
        return RAD_E_INVAL;

    if (m.n_taps > 0) RAD_ARCH_TRY(declare_dflash2(b, meta, ctx, m, (int)g.n_layer));

    rad_note(b, "Ricursive (ricursive_exl3): TP%d, %lld layers, hidden %lld, ffn %lld, "
                "heads %lld/%lld x %lld, embed_scale %g, valres %d, gate %d, swiglu_clamp %g, "
                "drafter %s",
             world, (long long)g.n_layer, (long long)E, (long long)g.n_ff_all,
             (long long)g.n_head_all, (long long)g.n_head_kv_all, (long long)g.head_dim,
             s.embed_scale, s.use_valres ? 1 : 0, s.use_gated_attention ? 1 : 0, s.ffn_clamp,
             m.have_df ? "DFlash2" : "none");
    return RAD_OK;
}

static void step(RadCtx* c, const RadBatch* batch) {
    if (!c || !batch) return;
    const int rank = rad_rank(c);
    const int slot = rad_slot(c);
    if (rank < 0 || rank >= MAX_RANKS || slot < 0 || slot >= MAX_SLOTS || !g_models[slot]) {
        rad_step_fail(c, "ricursive_exl3: rank or slot out of range or not declared");
        return;
    }
    const Model& m = *g_models[slot];
    const int64_t T = batch->n_tok, E = m.g.n_embd;

    if (batch->draft_pass != 0) {
        if (!m.have_df) {
            rad_step_fail(c, "ricursive_exl3: drafter pass requested, and no drafter is declared");
            return;
        }
        if (batch->draft_pass > 0) m.df.step(c, batch);
        else                       m.df.context(c, batch);
        return;
    }

    RAD_ISSUE_N(c, m.op_embed, T, praw(batch->token_ids, RAD_I32, T), RAD_W(m.w_tok),
                brows(m.b_x, T));
    if (m.op_embed_ar) RAD_ISSUE_N(c, m.op_embed_ar, T * E, brows(m.b_x, T), RAD_NONE);
    if (m.op_vr_seed) RAD_ISSUE(c, m.op_vr_seed, brows(m.b_x, T), brows(m.b_vr_seed, T));

    bool pend = false;
    for (size_t li = 0; li < m.layers.size(); ++li) {
        const Layer& l = m.layers[li];
        bool tap = false;
        for (int t = 0; t < m.n_taps; ++t) tap = tap || (m.tap_layer[t] == (int)li);
        const bool defer_attn = m.defer_add;
        const bool defer_mlp = m.defer_add && !tap && !l.proj.steered();

        l.attn.step(c, batch, pend, defer_attn);
        l.mlp.step(c, T, defer_attn, defer_mlp);
        pend = defer_mlp;
        l.proj.step(c, batch, 0, T);

        for (int t = 0; t < m.n_taps; ++t) {
            if (m.tap_layer[t] == (int)li) {
                RAD_ISSUE(c, m.op_tap, brows(m.b_x, T),
                          bcol(m.b_dfsrc, (int64_t)t * E, E, T));
            }
        }
    }

    if (pend && m.op_final_addnorm) {
        RAD_ISSUE(c, m.op_final_addnorm, brows(m.b_x, T), brows(m.b_h, T), RAD_W(m.w_out_norm),
                  brows(m.b_h, T));
    } else {
        if (pend)
            RAD_ISSUE(c, m.op_final_add, brows(m.b_x, T), brows(m.b_h, T), brows(m.b_x, T));
        RAD_ISSUE(c, m.op_final_norm, brows(m.b_x, T), RAD_W(m.w_out_norm), brows(m.b_h, T));
    }

    if (batch->n_out > 0) {
        RAD_ISSUE_N(c, m.op_gather, batch->n_out, brows(m.b_h, T),
                    praw(batch->out_ids, RAD_I32, batch->n_out), brows(m.b_hout, batch->n_out));
        issue_exl3_proj(c, m.op_logits, batch->n_out, m.wt_head, m.b_hout, m.b_logits);
    }
}

}  /* namespace ricursive_exl3 */

#ifndef RAD_ARCH_NO_EXPORTS
static const RadPluginInfo kPluginInfo = {
    RAD_PLUGIN_ARCH,
    "ricursive_exl3",
    "0.1.0",
    "Ricursive (RicursiveForCausalLM): PeriNorm, ValRes, 4:1 SWA/NoPE gated attention, clamped "
    "SwiGLU, DFlash2 (EXL3-V3)",
    ""
};

RAD_PLUGIN_ABI_LAYOUT_EXPORT
RAD_ARCH_PROBE(ricursive_exl3)
RAD_ARCH_CHAT_FORMAT(ricursive_exl3)
RAD_ARCH_MULTI_INSTANCE()

extern "C" {

uint32_t rad_plugin_abi_version(void) { return RAD_ABI_VERSION; }
const RadPluginInfo* rad_plugin_info(void) { return &kPluginInfo; }
const char* rad_arch_id(void) { return "ricursive"; }
const char* rad_arch_quant(void) { return "exl3"; }
int rad_arch_serves_imports(void) { return 0; }
int rad_arch_declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    return ricursive_exl3::declare(b, meta, ctx);
}
void rad_arch_step(RadCtx* c, const RadBatch* batch) {
    ricursive_exl3::step(c, batch);
}

}  /* extern "C" */
#endif
