/* nemotronh_exl3.cpp -- Nemotron-H (nemotron_h_omni / nemotron_h_puzzle) EXL3-V3 plugin.
 *
 * Implements Plugin ABI 46 for (nemotronh, exl3) with rad_arch_serves_imports() == 0:
 *   - Heterogeneous 88-layer Puzzle trunk (`layers_block_type`, per-layer `block_configs`):
 *       Mamba-2 (40 layers): EXL3-V3 `ssm_in_z` and `ssm_in_xbc` (row-mapped from `in_proj.weight`)
 *         sharing a 2-plane `Exl3Aq` (`h_buf = w.h` for BF16 `ssm_dt`), `ple_conv_bias`,
 *         `ssd_update` (anchor state when speculating), grouped `RMSNormGated`, EXL3-V3 `ssm_out`.
 *       NoPE GQA Attention (8 layers): separate EXL3-V3 `attn_q`, `attn_k`, `attn_v` sharing a
 *         3-plane `Exl3Aq` (`h_buf = 0`) with TP4 KV replication via `decl_exl3_weight_span`,
 *         `kv_store`, `attn_paged`, and EXL3-V3 `attn_output`.
 *       Latent MoE (40 layers): `ffn_latent_in` (`RAD_SHARD_NONE`), shared expert (`ffn_up_shexp`
 *         issued before `ffn_latent_out` overwrites `w.h`; supports BF16 and EXL3-V3 across TP1/2/4
 *         with `RAD_SHARD_COL` span support on `ffn_down_shexp`), `MoeQEXL3` (`c.ungated=1`,
 *         `c.expert_exl3i=1`, calling `moe_exl3_up` `relu2` + `moe_exl3_down`), `ffn_latent_out`.
 *   - Keeps `token_embd.weight` and `ssm_dt.weight` in BF16 (refusing `exl3i` with `RAD_E_DTYPE`).
 *   - Optional BF16 C-RADIO v4-H vision/video tower (`radio.h`) with text-only fallback when
 *     vision weights are absent.
 *   - Optional LiLiCorr drafter (`Dflash2(lili=1)` + `LiliCorrEXL3`) supporting BF16 and `exl3i`
 *     (natural or R16 replicated) `output.weight`.
 */
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <arch/rad_arch.h>
#include <arch/rad_block_dflash2.h>
#include <arch/rad_block_hc.h>
#include <arch/rad_block_vit.h>
#include "exl3_dense_op.h"
#include "exl3_fuse.h"
#include "rad_block_moe_q_exl3.h"
#include "rad_block_lilicorr_exl3.h"
#include "radio.h"

namespace nemotronh_exl3 {

using namespace rad::arch;
using namespace rad::exl3;

enum Kind { kMamba, kMoe, kAttn };

struct Shape {
    int64_t n_embd = 0, n_layer = 0, heads = 0, head_dim = 0, state = 0, groups = 0, conv = 0,
            latent = 0, ff_shared = 0;
    double route_scale = 1.0;
    std::vector<Kind> kind;
    std::vector<int64_t> experts, ff, top_k;
};

static const char* nh_gets(const RadModelMeta* m, const char* key, const char* fallback) {
    if (!m || !key) return fallback;
    if (const char* v = rad_meta_gets(m, key, nullptr)) return v;
    char buf[192];
    std::snprintf(buf, sizeof buf, "llm_config.%s", key);
    if (const char* v = rad_meta_gets(m, buf, nullptr)) return v;
    std::snprintf(buf, sizeof buf, "text_config.%s", key);
    if (const char* v = rad_meta_gets(m, buf, nullptr)) return v;
    return fallback;
}

static int64_t nh_geti(const RadModelMeta* m, const char* key, int64_t fallback) {
    if (!m || !key) return fallback;
    if (rad_meta_gets(m, key, nullptr)) return rad_meta_geti(m, key, fallback);
    char buf[192];
    std::snprintf(buf, sizeof buf, "llm_config.%s", key);
    if (rad_meta_gets(m, buf, nullptr)) return rad_meta_geti(m, buf, fallback);
    std::snprintf(buf, sizeof buf, "text_config.%s", key);
    if (rad_meta_gets(m, buf, nullptr)) return rad_meta_geti(m, buf, fallback);
    return fallback;
}

static double nh_getf(const RadModelMeta* m, const char* key, double fallback) {
    if (!m || !key) return fallback;
    if (rad_meta_gets(m, key, nullptr)) return rad_meta_getf(m, key, fallback);
    char buf[192];
    std::snprintf(buf, sizeof buf, "llm_config.%s", key);
    if (rad_meta_gets(m, buf, nullptr)) return rad_meta_getf(m, buf, fallback);
    std::snprintf(buf, sizeof buf, "text_config.%s", key);
    if (rad_meta_gets(m, buf, nullptr)) return rad_meta_getf(m, buf, fallback);
    return fallback;
}

static int check_not_exl3i(RadBuilder* b, const char* name) {
    RadEncoding enc{};
    if (rad_weight_encoding(b, name, &enc, nullptr, nullptr) == RAD_OK &&
        rad_enc_is(&enc, EXL3I_SCHEME)) {
        fprintf(stderr, "radiance: nemotronh_exl3: '%s' must remain BF16/F32, not exl3i\n", name);
        return RAD_E_DTYPE;
    }
    return RAD_OK;
}

static void slice_of(int64_t blocks, int world, int rank, int first, int64_t* lo, int64_t* hi) {
    const int p = ((rank - first) % world + world) % world;
    const int64_t base = blocks / world, extra = blocks % world;
    *lo = p * base + std::min<int64_t>(p, extra);
    *hi = *lo + base + (p < extra ? 1 : 0);
}

static rad_op decl_ar(RadBuilder* b, const Geom& g, rad_buf x, bool exact = false) {
    if (g.world <= 1) return 0;
    return exact ? decl_all_reduce_exact(b, g, x, g.n_embd, g.max_tok, g.dtype)
                 : decl_all_reduce(b, g, x);
}

/* ============================== Mamba-2 (EXL3-V3) ============================== */

struct MambaEXL3 {
    struct Wire {
        rad_buf x = 0;        /* [T, n_embd] residual stream */
        rad_buf h = 0;        /* [T, n_embd] normed input, then out projection */
        rad_buf z = 0;        /* [T, W] */
        rad_buf xbc = 0;      /* [T, W + 2 * GN] */
        rad_buf conv = 0;     /* [T, W + 2 * GN] */
        rad_buf dt = 0;       /* [T, H] */
        rad_buf y = 0;        /* [T, W] */
        rad_buf core_out = 0; /* [T, W] */
        Exl3AqBuf* aq = nullptr;
    };

    static constexpr int64_t kNormGroup = 1024;

    Geom g{};
    Wire w{};
    int layer = 0;
    int64_t H = 0, P = 0, N = 0, G = 0, W = 0, GN = 0;
    rad_kvgroup state = 0, history = 0;

    rad_weight w_norm = 0, w_dt = 0;
    rad_weight taps = 0, bias = 0, alog = 0, dtb = 0, dskip = 0, gain = 0;
    Exl3DenseWeight wt_in_z{}, wt_in_xbc{}, wt_out{};
    Exl3Aq aq_in{};

    rad_op op_norm = 0, op_addnorm = 0, op_in_z = 0, op_in_xbc = 0, op_in_dt = 0;
    rad_op op_conv = 0, op_prefill = 0, op_verify = 0, op_gate = 0, op_gnorm = 0, op_gain = 0;
    rad_op op_out = 0, op_ar = 0, op_add = 0;

    int declare(RadBuilder* b, Names& nm, const Geom& geom, const Shape& s, int l,
                const Wire& wire, const char* layer_pre, const char* mx_pre,
                rad_kvgroup st, rad_kvgroup cv) {
        g = geom;
        w = wire;
        layer = l;
        state = st;
        history = cv;
        H = s.heads / g.world;
        P = s.head_dim;
        N = s.state;
        G = s.groups / g.world;
        W = H * P;
        GN = G * N;
        const int64_t Wa = s.heads * s.head_dim, GNa = s.groups * s.state;
        const auto grp = grp_layer(l);

        RAD_ARCH_TRY(rad_bind_layer_kv(b, l, st));
        RAD_ARCH_TRY(rad_bind_layer_kv(b, l, cv));

        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_norm.weight", l),
                              nm.ckpt("%s.norm.weight", layer_pre)));
        w_norm = decl_w(b, nm.f("blk.%d.attn_norm.weight", l), RAD_F32, { g.n_embd },
                        RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp);
        if (!w_norm) return RAD_E_INVAL;

        /* Row maps from in_proj: [z (8192) | x (8192) | B (1024) | C (1024) | dt (128)]. */
        const char* src = nm.ckpt("%s.in_proj.weight", mx_pre);
        RAD_ARCH_TRY(map_rows(b, nm.f("blk.%d.ssm_in_z.weight", l), { { src, 0, Wa } }));
        RAD_ARCH_TRY(map_rows(b, nm.f("blk.%d.ssm_in_xbc.weight", l),
                              { { src, (int)Wa, Wa + 2 * GNa } }));
        RAD_ARCH_TRY(map_rows(b, nm.f("blk.%d.ssm_dt.weight", l),
                              { { src, (int)(2 * Wa + 2 * GNa), s.heads } }));

        RAD_ARCH_TRY(decl_exl3_weight(b, nm.f("blk.%d.ssm_in_z.weight", l), W, g.n_embd,
                                      RAD_SHARD_ROW, grp, 0, nullptr, &wt_in_z, g.world));
        const int64_t xbc_parts[3] = { W, GN, GN };
        RAD_ARCH_TRY(decl_exl3_weight(b, nm.f("blk.%d.ssm_in_xbc.weight", l), W + 2 * GN, g.n_embd,
                                      RAD_SHARD_ROW, grp, 3, xbc_parts, &wt_in_xbc, g.world));
        if (wt_in_z.is_exl3 && wt_in_xbc.is_exl3)
            RAD_ARCH_TRY(exl3_act_same("mamba ssm_in_z / ssm_in_xbc", l, { &wt_in_z, &wt_in_xbc }));

        RAD_ARCH_TRY(check_not_exl3i(b, nm.f("blk.%d.ssm_dt.weight", l)));
        w_dt = decl_w(b, nm.f("blk.%d.ssm_dt.weight", l), RAD_BF16, { H, g.n_embd },
                      RAD_ACCESS_PER_TOKEN, RAD_SHARD_ROW, grp);
        if (!w_dt) return RAD_E_INVAL;

        const char *tn = nm.f("blk.%d.ssm_conv1d.weight", l),
                   *bn = nm.f("blk.%d.ssm_conv1d.bias", l),
                   *an = nm.f("blk.%d.ssm_a_log", l), *dn = nm.f("blk.%d.ssm_dt.bias", l),
                   *sn = nm.f("blk.%d.ssm_d", l), *gn = nm.f("blk.%d.ssm_norm.weight", l);
        RAD_ARCH_TRY(map_copy(b, tn, nm.ckpt("%s.conv1d.weight", mx_pre)));
        RAD_ARCH_TRY(map_copy(b, bn, nm.ckpt("%s.conv1d.bias", mx_pre)));
        RAD_ARCH_TRY(map_copy(b, an, nm.ckpt("%s.A_log", mx_pre)));
        RAD_ARCH_TRY(map_copy(b, dn, nm.ckpt("%s.dt_bias", mx_pre)));
        RAD_ARCH_TRY(map_copy(b, sn, nm.ckpt("%s.D", mx_pre)));
        RAD_ARCH_TRY(map_copy(b, gn, nm.ckpt("%s.norm.weight", mx_pre)));
        taps = decl_w(b, tn, RAD_BF16, { W + 2 * GN, s.conv }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_ROW,
                      grp, 0, { W, GN, GN });
        bias = decl_w(b, bn, RAD_BF16, { W + 2 * GN }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_ROW, grp, 0,
                      { W, GN, GN });
        alog = decl_w(b, an, RAD_F32, { H }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_ROW, grp);
        dtb = decl_w(b, dn, RAD_F32, { H }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_ROW, grp);
        dskip = decl_w(b, sn, RAD_F32, { H }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_ROW, grp);
        gain = decl_w(b, gn, RAD_F32, { W }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_ROW, grp);
        if (!taps || !bias || !alog || !dtb || !dskip || !gain) return RAD_E_INVAL;

        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.ssm_out.weight", l),
                              nm.ckpt("%s.out_proj.weight", mx_pre)));
        RAD_ARCH_TRY(decl_exl3_weight(b, nm.f("blk.%d.ssm_out.weight", l), g.n_embd, W,
                                      RAD_SHARD_COL, grp, 0, nullptr, &wt_out, g.world));

        op_norm = rw(b, RAD_OP(b, "rmsnorm",
                               RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                          RAD_F64("eps", g.eps), RAD_F64("wadd", g.wadd),
                                          RAD_STR("dtype", g.dtype)),
                               RAD_WEIGHTS(w_norm)),
                     { w.x }, { w.h });
        op_addnorm = decl_addnorm(b, g, g.wadd, w_norm, w.x, w.h);

        /* Pass h_buf = w.h so BF16 ssm_dt still reads normed rows on the AQ path. */
        RAD_ARCH_TRY(aq_in.declare(b, g.max_tok, g.n_embd, "rmsnorm", g.eps, g.wadd, g.act_dtype,
                                   { &wt_in_z, &wt_in_xbc }, w.aq, w.x, 0, w_norm, w.h));
        if (exl3_fuse_on(EXL3_FUSE_ADDNORM)) aq_in.declare_res(b, w.h);

        op_in_z = decl_exl3_proj(b, g.max_tok, W, g.n_embd, g.dtype, wt_in_z, w.h, w.z, &aq_in, 0);
        op_in_xbc = decl_exl3_proj(b, g.max_tok, W + 2 * GN, g.n_embd, g.dtype, wt_in_xbc, w.h,
                                   w.xbc, &aq_in, 1);
        op_in_dt = decl_gemm_nt(b, g, H, g.n_embd, w_dt, w.h, w.dt);

        op_conv = rw(b, RAD_OP(b, "ple_conv_bias",
                               RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", W + 2 * GN),
                                          RAD_INT("width", s.conv), RAD_INT("dilation", 1),
                                          RAD_STR("dtype", "bf16")),
                               RAD_WEIGHTS(taps, bias)),
                     { w.xbc }, { w.conv });
        for (int verify = 0; verify < 2; ++verify) {
            const rad_op op =
                rw(b, RAD_OP(b, "ssd_update",
                             RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("heads", H),
                                        RAD_INT("head_dim", P), RAD_INT("d_state", N),
                                        RAD_INT("groups", G),
                                        RAD_STR("mode", verify ? "verify" : "prefill"),
                                        RAD_STR("dtype", "bf16"),
                                        RAD_STR("state_form",
                                                g.max_spec > 0 ? "anchor" : "per_candidate")),
                             RAD_WEIGHTS(alog, dtb, dskip)),
                   { w.conv, w.dt }, { w.y });
            if (verify) op_verify = op;
            else        op_prefill = op;
        }
        op_gate = rw(b, RAD_OP(b, "act_mul",
                               RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", W),
                                          RAD_STR("act", "silu"), RAD_STR("dtype", "bf16")),
                               RAD_NOWEIGHTS),
                     { w.z, w.y }, { w.core_out });
        op_gnorm = rw(b, RAD_OP(b, "rmsnorm",
                                RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok * (W / kNormGroup)),
                                           RAD_INT("n", kNormGroup), RAD_F64("eps", g.eps),
                                           RAD_STR("dtype", "bf16")),
                                RAD_NOWEIGHTS),
                      { w.core_out }, { w.core_out });
        op_gain = rw(b, RAD_OP(b, "mul_weight",
                               RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", W),
                                          RAD_STR("dtype", "bf16")),
                               RAD_WEIGHTS(gain)),
                     { w.core_out }, { w.core_out });
        op_out = decl_exl3_proj(b, g.max_tok, g.n_embd, W, g.dtype, wt_out, w.core_out, w.h);
        op_ar = decl_ar(b, g, w.h);
        op_add = rw(b, RAD_OP(b, "add",
                              RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                         RAD_STR("dtype", g.dtype)),
                              RAD_NOWEIGHTS),
                    { w.x, w.h }, { w.x });
        if (!op_norm || !op_in_z || !op_in_xbc || !op_in_dt || !op_conv || !op_prefill ||
            !op_verify || !op_gate || !op_gnorm || !op_gain || !op_out ||
            (g.world > 1 && !op_ar) || !op_add)
            return RAD_E_INVAL;
        return RAD_OK;
    }

    void step(RadCtx* c, const RadBatch* batch, bool pend, bool defer) const {
        const auto *st = kv_batch(batch, state), *cv = kv_batch(batch, history);
        if (!st || !cv || !st->state_index || !cv->state_index) {
            rad_step_fail(c, "nemotronh_exl3: Mamba-2 requires recurrent and convolution state indices");
            return;
        }
        const int64_t T = batch->n_tok, S = batch->n_seq;
        const int64_t pitch = st->state_index_pitch > 0 ? st->state_index_pitch : 1;

        const Exl3Aq* aqi = issue_in_norm(c, T, pend, op_add, op_addnorm, op_norm, aq_in, w.x, w.h,
                                          w_norm);
        issue_exl3_proj(c, op_in_z, T, wt_in_z, w.h, w.z, aqi);
        issue_exl3_proj(c, op_in_xbc, T, wt_in_xbc, w.h, w.xbc, aqi);
        RAD_ISSUE_N(c, op_in_dt, T, brows(w.h, T), RAD_W(w_dt), brows(w.dt, T));

        int64_t D = 0, DT = 0;
        batch_split(batch, &D, &DT);
        for (int verify = 1; verify >= 0; --verify) {
            const int64_t seq0 = verify ? 0 : D, seqs = verify ? D : S - D, rows = verify ? DT : T;
            if (!seqs) continue;
            const RadOperand cu = praw(batch->cu_seqlens + seq0, RAD_I32, seqs + 1);
            const RadOperand init = praw(batch->ctx_lens + seq0, RAD_I32, seqs);
            const RadOperand accepted =
                verify ? praw(batch->num_accepted, RAD_I32, seqs) : RAD_NONE;
            RAD_ISSUE_N(c, op_conv, rows, brows(w.xbc, rows), RAD_W(taps),
                        kv_cache(history, layer), cu, RAD_NONE,
                        praw(cv->state_index + seq0, RAD_I32, seqs), init, accepted,
                        RAD_W(bias), brows(w.conv, rows));
            RAD_ISSUE_N(c, verify ? op_verify : op_prefill, rows, bcol(w.conv, 0, W, rows),
                        bcol(w.conv, W, GN, rows), bcol(w.conv, W + GN, GN, rows),
                        brows(w.dt, rows), RAD_W(alog), RAD_W(dtb), RAD_W(dskip),
                        kv_cache(state, layer),
                        praw2(st->state_index + seq0 * pitch, RAD_I32, seqs, pitch), cu, accepted,
                        init, brows(w.y, rows));
        }

        RAD_ISSUE_N(c, op_gate, T, brows(w.z, T), brows(w.y, T), brows(w.core_out, T));
        RAD_ISSUE_N(c, op_gnorm, T * (W / kNormGroup), brows(w.core_out, T), RAD_NONE,
                    brows(w.core_out, T));
        RAD_ISSUE_N(c, op_gain, T, brows(w.core_out, T), RAD_W(gain), brows(w.core_out, T));
        issue_exl3_proj(c, op_out, T, wt_out, w.core_out, w.h);
        if (op_ar) RAD_ISSUE_N(c, op_ar, T * g.n_embd, brows(w.h, T), RAD_NONE);
        if (!defer) RAD_ISSUE(c, op_add, brows(w.x, T), brows(w.h, T), brows(w.x, T));
    }
};

/* ============================== NoPE GQA Attention (EXL3-V3) ============================== */

struct AttnNoPeEXL3 {
    struct Wire {
        rad_buf x = 0;      /* [T, n_embd] */
        rad_buf h = 0;      /* [T, n_embd] */
        rad_buf q = 0;      /* [T, q_dim] */
        rad_buf k = 0;      /* [T, kv_dim] */
        rad_buf v = 0;      /* [T, kv_dim] */
        rad_buf attn = 0;   /* [T, q_dim] */
        Exl3AqBuf* aq = nullptr;
    };

    Geom g{};
    Wire w{};
    int layer = 0;
    rad_kvgroup kv = 0;

    rad_weight w_norm = 0;
    Exl3DenseWeight wt_q{}, wt_k{}, wt_v{}, wt_o{};
    Exl3Aq aq_in{};

    rad_op op_norm = 0, op_addnorm = 0, op_q = 0, op_k = 0, op_v = 0;
    rad_op op_attn = 0, op_kv_store = 0, op_o = 0, op_ar = 0, op_add = 0;

    int declare(RadBuilder* b, Names& nm, const Geom& geom, int l, rad_kvgroup group,
                const Wire& wire, const char* layer_pre, const char* mx_pre) {
        g = geom;
        w = wire;
        layer = l;
        kv = group;
        const int64_t q_dim = g.q_dim(), kv_dim = g.kv_dim();
        const auto grp = grp_layer(l);

        RAD_ARCH_TRY(rad_bind_layer_kv(b, l, kv));

        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_norm.weight", l),
                              nm.ckpt("%s.norm.weight", layer_pre)));
        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_q.weight", l),
                              nm.ckpt("%s.q_proj.weight", mx_pre)));
        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_k.weight", l),
                              nm.ckpt("%s.k_proj.weight", mx_pre)));
        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_v.weight", l),
                              nm.ckpt("%s.v_proj.weight", mx_pre)));
        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_output.weight", l),
                              nm.ckpt("%s.o_proj.weight", mx_pre)));

        w_norm = decl_w(b, nm.f("blk.%d.attn_norm.weight", l), RAD_F32, { g.n_embd },
                        RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp);
        if (!w_norm) return RAD_E_INVAL;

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
        {
            const Exl3DenseWeight* ex[3] = {};
            int nex = 0;
            if (wt_q.is_exl3) ex[nex++] = &wt_q;
            if (wt_k.is_exl3) ex[nex++] = &wt_k;
            if (wt_v.is_exl3) ex[nex++] = &wt_v;
            if (nex == 3) RAD_ARCH_TRY(exl3_act_same("attn q / k / v", l, { ex[0], ex[1], ex[2] }));
            else if (nex == 2) RAD_ARCH_TRY(exl3_act_same("attn q / k / v", l, { ex[0], ex[1] }));
        }

        RAD_ARCH_TRY(decl_exl3_weight(b, nm.f("blk.%d.attn_output.weight", l), g.n_embd, q_dim,
                                      RAD_SHARD_COL, grp, 0, nullptr, &wt_o, g.world));

        op_norm = rw(b, RAD_OP(b, "rmsnorm",
                               RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                          RAD_F64("eps", g.eps), RAD_F64("wadd", g.wadd),
                                          RAD_STR("dtype", g.dtype)),
                               RAD_WEIGHTS(w_norm)),
                     { w.x }, { w.h });
        op_addnorm = decl_addnorm(b, g, g.wadd, w_norm, w.x, w.h);

        RAD_ARCH_TRY(aq_in.declare(b, g.max_tok, g.n_embd, "rmsnorm", g.eps, g.wadd, g.act_dtype,
                                   { &wt_q, &wt_k, &wt_v }, w.aq, w.x, 0, w_norm, 0));
        if (exl3_fuse_on(EXL3_FUSE_ADDNORM)) aq_in.declare_res(b, w.h);

        op_q = decl_exl3_proj(b, g.max_tok, q_dim, g.n_embd, g.dtype, wt_q, w.h, w.q, &aq_in, 0);
        op_k = decl_exl3_proj(b, g.max_tok, kv_dim, g.n_embd, g.dtype, wt_k, w.h, w.k, &aq_in, 1);
        op_v = decl_exl3_proj(b, g.max_tok, kv_dim, g.n_embd, g.dtype, wt_v, w.h, w.v, &aq_in, 2);

        op_attn = rw(b, RAD_OP(b, "attn_paged",
                               RAD_PARAMS(RAD_RANGE("q_len", 1, g.max_tok),
                                          RAD_INT("head_dim", g.head_dim), RAD_INT("gqa", g.gqa()),
                                          RAD_INT("causal", 1), RAD_INT("window", 0),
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
        op_o = decl_exl3_proj(b, g.max_tok, g.n_embd, q_dim, g.dtype, wt_o, w.attn, w.h);
        op_ar = decl_ar(b, g, w.h);
        op_add = rw(b, RAD_OP(b, "add",
                              RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                         RAD_STR("dtype", g.dtype)),
                              RAD_NOWEIGHTS),
                    { w.x, w.h }, { w.x });
        if (!op_norm || !op_q || !op_k || !op_v || !op_attn || !op_kv_store || !op_o ||
            (g.world > 1 && !op_ar) || !op_add)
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
        issue_exl3_proj(c, op_v, T, wt_v, w.h, w.v, aqi);

        RAD_ISSUE(c, op_kv_store, brows(w.k, T), brows(w.v, T), praw(slot, RAD_I32, T),
                  kv_cache(kv, layer));
        RAD_ISSUE_N(c, op_attn, batch->max_q_len, brows(w.q, T), kv_cache(kv, layer),
                    praw2(table, RAD_I32, batch->n_seq, kvb ? kvb->block_table_pitch : 0),
                    praw(used, RAD_I32, batch->n_seq), RAD_NONE, RAD_NONE,
                    praw(batch->cu_seqlens, RAD_I32, batch->n_seq + 1), brows(w.attn, T));

        issue_exl3_proj(c, op_o, T, wt_o, w.attn, w.h);
        if (op_ar) RAD_ISSUE_N(c, op_ar, T * g.n_embd, brows(w.h, T), RAD_NONE);
        if (!defer) RAD_ISSUE(c, op_add, brows(w.x, T), brows(w.h, T), brows(w.x, T));
    }
};

/* ============================== Latent MoE (EXL3-V3) ============================== */

struct LatentMoeEXL3 {
    struct Wire {
        rad_buf x = 0;      /* [T, n_embd] residual stream */
        rad_buf h = 0;      /* [T, n_embd] normed input, then block delta after fc2/join */
        rad_buf lat = 0;    /* [T, latent] fc1 output, then routed gather sum */
        rad_buf sup = 0;    /* [T, sh_w] shared up output */
        rad_buf sff = 0;    /* [T, sh_w] shared relu2 output */
        rad_buf sout = 0;   /* [T, n_embd] shared down output */
        MoeQEXL3::Wire moe{};
        Exl3AqBuf* aq = nullptr;
    };

    Geom g{};
    Wire w{};
    int64_t sh_w = 0;

    rad_weight w_norm = 0;
    Exl3DenseWeight wt_fc1{}, wt_fc2{}, wt_sh_up{}, wt_sh_dn{};
    Exl3Aq aq_in{};
    MoeQEXL3 moe{};

    rad_op op_norm = 0, op_addnorm = 0, op_fc1 = 0, op_fc2 = 0;
    rad_op op_sh_up = 0, op_sh_act = 0, op_sh_dn = 0, op_join = 0, op_ar = 0, op_add = 0;

    int declare(RadBuilder* b, Names& nm, const Geom& geom, const Shape& s, int l,
                const Wire& wire, const char* layer_pre, const char* mx_pre, MoeQEXL3::Src& ms,
                int64_t sh_lo, int64_t sh_hi, int64_t sh_width, int64_t sh_tot) {
        g = geom;
        w = wire;
        sh_w = sh_width;
        const auto grp = grp_layer(l);

        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.ffn_norm.weight", l),
                              nm.ckpt("%s.norm.weight", layer_pre)));
        w_norm = decl_w(b, nm.f("blk.%d.ffn_norm.weight", l), RAD_F32, { g.n_embd },
                        RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp);
        if (!w_norm) return RAD_E_INVAL;

        op_norm = rw(b, RAD_OP(b, "rmsnorm",
                               RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                          RAD_F64("eps", g.eps), RAD_F64("wadd", g.wadd),
                                          RAD_STR("dtype", g.dtype)),
                               RAD_WEIGHTS(w_norm)),
                     { w.x }, { w.h });
        op_addnorm = decl_addnorm(b, g, g.wadd, w_norm, w.x, w.h);

        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.ffn_latent_in.weight", l),
                              nm.ckpt("%s.fc1_latent_proj.weight", mx_pre)));
        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.ffn_latent_out.weight", l),
                              nm.ckpt("%s.fc2_latent_proj.weight", mx_pre)));
        RAD_ARCH_TRY(decl_exl3_weight(b, nm.f("blk.%d.ffn_latent_in.weight", l), s.latent,
                                      g.n_embd, RAD_SHARD_NONE, grp, 0, nullptr, &wt_fc1,
                                      g.world));
        RAD_ARCH_TRY(decl_exl3_weight(b, nm.f("blk.%d.ffn_latent_out.weight", l), g.n_embd,
                                      s.latent, RAD_SHARD_NONE, grp, 0, nullptr, &wt_fc2,
                                      g.world));

        if (sh_w > 0) {
            RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.ffn_up_shexp.weight", l),
                                  nm.ckpt("%s.shared_experts.up_proj.weight", mx_pre)));
            RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.ffn_down_shexp.weight", l),
                                  nm.ckpt("%s.shared_experts.down_proj.weight", mx_pre)));
            RAD_ARCH_TRY(decl_exl3_weight_span(b, nm.f("blk.%d.ffn_up_shexp.weight", l), sh_w,
                                               g.n_embd, RAD_SHARD_ROW, grp, 0, nullptr, &wt_sh_up,
                                               g.world, sh_lo, sh_hi, sh_tot));
            RAD_ARCH_TRY(decl_exl3_weight_span(b, nm.f("blk.%d.ffn_down_shexp.weight", l), g.n_embd,
                                               sh_w, RAD_SHARD_COL, grp, 0, nullptr, &wt_sh_dn,
                                               g.world, sh_lo, sh_hi, sh_tot));
        }

        /* Pack {fc1, sh_up} into 2-plane AQ when both are EXL3-V3 a8g128; otherwise pack {fc1}
         * alone and always write w.h so GlmRouter and a BF16/f16 shared expert stay fed. */
        if (sh_w > 0 && exl3_aq_weight(wt_fc1) && exl3_aq_weight(wt_sh_up)) {
            RAD_ARCH_TRY(exl3_act_same("moe latent_in / sh_up", l, { &wt_fc1, &wt_sh_up }));
            RAD_ARCH_TRY(aq_in.declare(b, g.max_tok, g.n_embd, "rmsnorm", g.eps, g.wadd,
                                       g.act_dtype, { &wt_fc1, &wt_sh_up }, w.aq, w.x, 0,
                                       w_norm, w.h));
        } else if (exl3_aq_weight(wt_fc1)) {
            RAD_ARCH_TRY(aq_in.declare(b, g.max_tok, g.n_embd, "rmsnorm", g.eps, g.wadd,
                                       g.act_dtype, { &wt_fc1 }, w.aq, w.x, 0, w_norm, w.h));
        }
        if (aq_in.op && exl3_fuse_on(EXL3_FUSE_ADDNORM)) aq_in.declare_res(b, w.h);

        op_fc1 = decl_exl3_proj(b, g.max_tok, s.latent, g.n_embd, g.dtype, wt_fc1, w.h, w.lat,
                                aq_in.op ? &aq_in : nullptr, 0);
        if (sh_w > 0) {
            const bool sh_aq = aq_in.op && aq_in.planes == 2;
            op_sh_up = decl_exl3_proj(b, g.max_tok, sh_w, g.n_embd, g.dtype, wt_sh_up, w.h, w.sup,
                                      sh_aq ? &aq_in : nullptr, sh_aq ? 1 : 0);
        }

        Geom ge = g;
        ge.n_embd = s.latent;
        ge.n_ff_all = s.ff[(size_t)l];
        MoeQEXL3::Wire mw = w.moe;
        mw.h.x = w.lat;
        mw.route = w.h;
        RAD_ARCH_TRY(moe.declare(b, nm, ge, l, mw, ms, /*fold=*/false, /*add_out=*/false));

        /* fc2 writes w.h after sh_up and moe have finished reading w.h. */
        op_fc2 = decl_exl3_proj(b, g.max_tok, g.n_embd, s.latent, g.dtype, wt_fc2, w.lat, w.h);

        if (sh_w > 0) {
            op_sh_act = rw(b, RAD_OP(b, "act_mul",
                                     RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", sh_w),
                                                RAD_STR("act", "relu"), RAD_STR("dtype", g.dtype)),
                                     RAD_NOWEIGHTS),
                           { w.sup, w.sup }, { w.sff });
            op_sh_dn = decl_exl3_proj(b, g.max_tok, g.n_embd, sh_w, g.dtype, wt_sh_dn, w.sff,
                                      w.sout);
            op_join = rw(b, RAD_OP(b, "add",
                                   RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                              RAD_STR("dtype", g.dtype)),
                                   RAD_NOWEIGHTS),
                         { w.h, w.sout }, { w.h });
            if (!op_sh_up || !op_sh_act || !op_sh_dn || !op_join) return RAD_E_INVAL;
        }
        op_ar = decl_ar(b, g, w.h);
        op_add = rw(b, RAD_OP(b, "add",
                              RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                         RAD_STR("dtype", g.dtype)),
                              RAD_NOWEIGHTS),
                    { w.x, w.h }, { w.x });
        if (!op_norm || !op_fc1 || !op_fc2 || (g.world > 1 && !op_ar) || !op_add)
            return RAD_E_INVAL;
        return RAD_OK;
    }

    void step(RadCtx* c, const RadBatch* batch, bool pend, bool defer) const {
        const int64_t T = batch->n_tok;
        const Exl3Aq* aqi = issue_in_norm(c, T, pend, op_add, op_addnorm, op_norm, aq_in, w.x, w.h,
                                          w_norm);
        issue_exl3_proj(c, op_fc1, T, wt_fc1, w.h, w.lat, aqi);
        if (sh_w > 0)
            issue_exl3_proj(c, op_sh_up, T, wt_sh_up, w.h, w.sup,
                            (aqi && aq_in.planes == 2) ? aqi : nullptr);
        moe.step(c, batch);
        issue_exl3_proj(c, op_fc2, T, wt_fc2, w.lat, w.h);
        if (sh_w > 0) {
            RAD_ISSUE_N(c, op_sh_act, T, brows(w.sup, T), brows(w.sup, T), brows(w.sff, T));
            issue_exl3_proj(c, op_sh_dn, T, wt_sh_dn, w.sff, w.sout);
            RAD_ISSUE_N(c, op_join, T, brows(w.h, T), brows(w.sout, T), brows(w.h, T));
        }
        if (op_ar) RAD_ISSUE_N(c, op_ar, T * g.n_embd, brows(w.h, T), RAD_NONE);
        if (!defer) RAD_ISSUE(c, op_add, brows(w.x, T), brows(w.h, T), brows(w.x, T));
    }
};

struct Layer {
    Kind kind = kMamba;
    MambaEXL3 mamba{};
    AttnNoPeEXL3 attn{};
    LatentMoeEXL3 moe{};
    HcProject proj{};
};

struct Model {
    Names nm{};
    Geom g{};
    Shape s{};
    std::vector<Layer> layers;

    rad_kvgroup kv_attn = 0, kv_state = 0, kv_conv = 0;
    rad_buf b_x = 0, b_h = 0, b_hout = 0, b_logits = 0, b_proj_on = 0;
    Exl3AqBuf aq{};

    MambaEXL3::Wire mw{};
    AttnNoPeEXL3::Wire aw{};
    LatentMoeEXL3::Wire ew{};
    std::map<std::tuple<int64_t, int64_t, int64_t>, MoeQEXL3::Wire> classes;

    rad_weight w_tok = 0, w_out_norm = 0;
    Exl3DenseWeight wt_head{};
    rad_op op_embed = 0, op_embed_ar = 0, op_final_norm = 0, op_final_addnorm = 0,
           op_final_add = 0, op_gather = 0, op_logits = 0;
    bool defer_add = false;

    Radio radio{};
    MediaRows media{};

    enum { MAX_TAPS = 8 };
    int n_taps = 0;
    int tap_layer[MAX_TAPS] = {};
    rad_buf b_dfsrc = 0;
    rad_op op_tap = 0;
    bool have_df = false;
    rad_kvgroup kv_draft = 0;
    Dflash2 df{};
    Dflash2::Wire dfw{};
    LiliCorrEXL3 lili{};
    LiliCorrEXL3::Wire lw{};
};

static std::unique_ptr<Model> g_models[MAX_SLOTS];
static thread_local std::unique_ptr<Model> g_probe_model;

static int read_shape(const RadModelMeta* meta, Shape& s) {
    s.n_embd = meta->n_embd;
    s.n_layer = meta->n_layers;
    s.heads = nh_geti(meta, "mamba_num_heads", 0);
    s.head_dim = nh_geti(meta, "mamba_head_dim", 0);
    s.state = nh_geti(meta, "ssm_state_size", 0);
    s.groups = nh_geti(meta, "n_groups", 0);
    s.conv = nh_geti(meta, "conv_kernel", 0);
    s.latent = nh_geti(meta, "moe_latent_size", 0);
    s.ff_shared = nh_geti(meta, "moe_shared_expert_intermediate_size", 0) *
                  nh_geti(meta, "n_shared_experts", 0);
    s.route_scale = nh_getf(meta, "routed_scaling_factor", 0.0);

    bool kinds_ok = true;
    for_each_token(nh_gets(meta, "layers_block_type", ""), [&](const char* t, size_t n) {
        const std::string k(t, n);
        if (k == "mamba") s.kind.push_back(kMamba);
        else if (k == "moe") s.kind.push_back(kMoe);
        else if (k == "attention") s.kind.push_back(kAttn);
        else kinds_ok = false;
        return true;
    });
    s.experts.assign((size_t)s.n_layer, 0);
    s.ff.assign((size_t)s.n_layer, 0);
    s.top_k.assign((size_t)s.n_layer, 0);
    bool moe_ok = true;
    for (int64_t l = 0; l < (int64_t)s.kind.size() && l < s.n_layer; ++l) {
        if (s.kind[(size_t)l] != kMoe) continue;
        char key[96];
        auto per = [&](const char* field, const char* global) {
            std::snprintf(key, sizeof key, "block_configs.%lld.%s", (long long)l, field);
            return nh_geti(meta, key, nh_geti(meta, global, 0));
        };
        s.experts[(size_t)l] = per("n_routed_experts", "n_routed_experts");
        s.ff[(size_t)l] = per("moe_intermediate_size", "moe_intermediate_size");
        s.top_k[(size_t)l] = per("num_experts_per_tok", "num_experts_per_tok");
        moe_ok = moe_ok && s.experts[(size_t)l] > 0 && s.ff[(size_t)l] > 0 &&
                 s.top_k[(size_t)l] > 0 && s.top_k[(size_t)l] <= s.experts[(size_t)l] &&
                 s.experts[(size_t)l] <= 512 && s.ff[(size_t)l] % RAD_SCALE_GROUP == 0;
    }

    bool unclamped = true;
    {
        std::vector<double> lim;
        for_each_token(nh_gets(meta, "time_step_limit", ""), [&](const char* t, size_t) {
            lim.push_back(std::strtod(t, nullptr));
            return true;
        });
        unclamped = lim.empty() || (lim.size() == 2 && lim[0] <= 0 && std::isinf(lim[1]));
    }
    const char* act = nh_gets(meta, "mlp_hidden_act", nh_gets(meta, "hidden_act", ""));
    const struct {
        const char* what;
        bool ok;
    } need[] = {
        { "a block type per layer (mamba, moe, attention)",
          kinds_ok && (int64_t)s.kind.size() == s.n_layer },
        { "Mamba-2 heads of 64 in groups that divide them",
          s.head_dim == 64 && s.heads > 0 && s.groups > 0 && s.heads % s.groups == 0 },
        { "a Mamba-2 inner width of whole 1024-wide norm groups",
          (s.heads * s.head_dim) % (s.groups * MambaEXL3::kNormGroup) == 0 ||
              (s.heads * s.head_dim) == s.groups * MambaEXL3::kNormGroup },
        { "a state of 128", s.state == 128 },
        { "a 4-tap convolution with bias", s.conv == 4 && nh_geti(meta, "use_conv_bias", 0) != 0 },
        { "no in_proj or out_proj bias",
          nh_geti(meta, "mamba_proj_bias", 0) == 0 && nh_geti(meta, "use_bias", 0) == 0 },
        { "an unclamped dt (time_step_limit (0, inf))", unclamped },
        { "a SiLU Mamba activation",
          !std::strcmp(nh_gets(meta, "mamba_hidden_act", "silu"), "silu") },
        { "relu2 experts", !std::strcmp(act, "relu2") },
        { "routed layers with experts, width and top-k", moe_ok },
        { "a latent of whole 128-column blocks",
          s.latent > 0 && s.latent % RAD_SCALE_GROUP == 0 },
        { "one shared expert of whole 128-column blocks",
          nh_geti(meta, "n_shared_experts", 0) == 1 && s.ff_shared >= 0 &&
          s.ff_shared % RAD_SCALE_GROUP == 0 },
        { "sigmoid scoring",
          !std::strcmp(nh_gets(meta, "scoring_func", ""), "sigmoid") },
        { "ungrouped routing", nh_geti(meta, "n_group", 1) == 1 && nh_geti(meta, "topk_group", 1) == 1 },
        { "a positive routed_scaling_factor", s.route_scale > 0 },
        { "no attention or MLP bias",
          nh_geti(meta, "attention_bias", 0) == 0 && nh_geti(meta, "mlp_bias", 0) == 0 },
        { "no MTP layers", nh_geti(meta, "num_nextn_predict_layers", 0) == 0 },
        { "a residual stream in the activation dtype", nh_geti(meta, "residual_in_fp32", 0) == 0 },
        { "untied embeddings", nh_geti(meta, "tie_word_embeddings", 0) == 0 },
    };
    for (const auto& n : need) {
        if (!n.ok) {
            fprintf(stderr, "radiance: nemotronh_exl3: requires %s\n", n.what);
            return RAD_E_UNSUPPORTED;
        }
    }
    return RAD_OK;
}

static int declare_lilicorr(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx,
                            Model& m, int base_layer) {
    Names& nm = m.nm;
    Geom dg{};
    RAD_ARCH_TRY(drafter_geom(dg, m.g, meta, "LiLiCorr", /*kv_repl_ok=*/true));

    auto dc_i = [&](const char* k, long long d) {
        char key[160];
        std::snprintf(key, sizeof key, "draft.dflash_config.%s", k);
        return rad_meta_geti(meta, key, d);
    };
    auto dc_f = [&](const char* k, double d) {
        char key[160];
        std::snprintf(key, sizeof key, "draft.dflash_config.%s", k);
        return rad_meta_getf(meta, key, d);
    };
    const long long trained = rad_meta_geti(meta, "draft.block_size", dc_i("block_size", 0));
    Dflash2::Config dc{};
    dc.lili   = 1;
    dc.n_taps = m.n_taps;
    dc.block  = ctx->max_spec + 1;
    dc.taps   = dc_i("conv_kernel_size", 2);
    dc.group  = dc_i("conv_group_size", 16);
    dc.causal = dc_i("causal", 0) ? 1 : 0;
    if (dc_i("use_swa", 0))
        dc.window = dc_i("swa_window_size", rad_meta_geti(meta, "draft.sliding_window", 0));
    if (trained <= 1 || dc.block != trained) {
        fprintf(stderr, "radiance: nemotronh_exl3: LiLiCorr trained at block_size %lld (%lld "
                        "drafts), requested %d\n", trained, trained - 1, ctx->max_spec);
        return RAD_E_UNSUPPORTED;
    }
    if (!dc_i("lilicorr_enabled", 0) || !rad_meta_geti(meta, "draft.attention_sink_bias",
                                                         dc_i("attention_sink_bias", 0))) {
        fprintf(stderr, "radiance: nemotronh_exl3: draft dflash_config lacks lilicorr_enabled or "
                        "attention_sink_bias\n");
        return RAD_E_UNSUPPORTED;
    }
    const double escale = dc_f("input_embedding_scale", 1.0);
    if (escale != 1.0) {
        fprintf(stderr, "radiance: nemotronh_exl3: LiLiCorr input_embedding_scale %g is "
                        "unsupported\n", escale);
        return RAD_E_UNSUPPORTED;
    }
    LiliCorrEXL3::Config lc{};
    lc.steps   = dc.steps();
    lc.k       = dc_i("lilicorr_candidate_topk", 8);
    lc.hs      = dc_i("lilicorr_hidden_size", 1024);
    lc.n_head  = dc_i("lilicorr_num_heads", 8);
    lc.n_layer = dc_i("lilicorr_num_layers", 2);
    lc.mlp     = (int64_t)std::llround((double)lc.hs * dc_f("lilicorr_mlp_ratio", 2.0));
    lc.fdim    = dc_i("lilicorr_factor_dim", 1024);
    lc.eps     = dg.eps;
    lc.vec_eps = dc_f("lilicorr_vector_eps", 1e-4);
    lc.scale   = dc_f("lilicorr_logit_scale", 8.0);
    if (lc.k < 2 || lc.k > 64 || (lc.k & (lc.k - 1)) || lc.steps * lc.k > 64 ||
        lc.hs % lc.n_head || lc.hs / lc.n_head > 128) {
        fprintf(stderr, "radiance: nemotronh_exl3: LiLiCorr lattice (%lld x %lld, %lld heads / "
                        "%lld) is outside lili_attn bounds\n",
                (long long)lc.steps, (long long)lc.k, (long long)lc.n_head, (long long)lc.hs);
        return RAD_E_UNSUPPORTED;
    }

    RAD_ARCH_TRY(drafter_kv_group(b, nm, ctx, dg, dc.window, base_layer, &m.kv_draft));

    const int64_t qd = dg.n_head * dg.head_dim;
    const int64_t kvd = dg.n_head_kv * dg.head_dim;
    int64_t qr = dg.max_seqs * dc.block;
    if (qr > dg.max_tok) qr = dg.max_tok;
    const int64_t sr = dg.max_seqs * dc.steps();
    const int64_t lr = sr * lc.k;
    const int64_t E = dg.n_embd;
    const uint32_t A = dg.act_dtype;

    Dflash2::Wire& dw = m.dfw;
    dw.src     = m.b_dfsrc;
    dw.c       = decl_b(b, nm.f("df_c"),    A, { dg.max_tok, E }, RAD_BUF_PERSIST);
    dw.ck      = decl_b(b, nm.f("df_ck"),   A, { dg.max_tok, kvd });
    dw.cv      = decl_b(b, nm.f("df_cv"),   A, { dg.max_tok, kvd });
    dw.x       = decl_b(b, nm.f("df_x"),    A, { qr, E });
    dw.h       = decl_b(b, nm.f("df_h"),    A, { qr, E });
    dw.h2      = decl_b(b, nm.f("df_h2"),   A, { qr, E });
    dw.coef    = decl_b(b, nm.f("df_coef"), A, { qr, dc.coef_dim(E) });
    dw.q       = decl_b(b, nm.f("df_q"),    A, { qr, qd });
    dw.k       = decl_b(b, nm.f("df_k"),    A, { qr, kvd });
    dw.v       = decl_b(b, nm.f("df_v"),    A, { qr, kvd });
    dw.attn    = decl_b(b, nm.f("df_attn"), A, { qr, qd });
    dw.gate_up = decl_b(b, nm.f("df_gate_up"), A, { qr, 2 * dg.n_ff });
    dw.ffn     = decl_b(b, nm.f("df_ffn"),  A, { qr, dg.n_ff });
    RAD_ARCH_TRY(Dflash2::probe_i8(b, nm, "draft", &dc.act_i8, &dc.act_g8));
    dc.fc_mapped = true;
    const uint32_t dqt = dc.act_i8 ? RAD_I8 : RAD_F8E4M3;
    const int64_t  dqg = dc.act_i8 ? dc.act_g8 : (int64_t)RAD_SCALE_GROUP;
    if (dc.act_i8 && ((dc.n_taps * E) % dqg || E % dqg || qd % dqg || dg.n_ff % dqg)) {
        fprintf(stderr, "radiance: nemotronh_exl3: rotated int8 LiLiCorr requires widths aligned "
                        "to %lld\n", (long long)dqg);
        return RAD_E_INVAL;
    }
    auto dqs = [&](int64_t n) { return (n + dqg - 1) / dqg; };
    dw.srcq    = decl_b(b, nm.f("df_srcq"), dqt,     { dg.max_tok, dc.n_taps * E });
    dw.srcs    = decl_b(b, nm.f("df_srcs"), RAD_F32, { dg.max_tok, dqs(dc.n_taps * E) });
    dw.cq      = decl_b(b, nm.f("df_cq"),   dqt,     { dg.max_tok, E });
    dw.cs      = decl_b(b, nm.f("df_cs"),   RAD_F32, { dg.max_tok, dqs(E) });
    dw.h2q     = decl_b(b, nm.f("df_h2q"),  dqt,     { qr, E });
    dw.h2s     = decl_b(b, nm.f("df_h2s"),  RAD_F32, { qr, dqs(E) });
    dw.atq     = decl_b(b, nm.f("df_atq"),  dqt,     { qr, qd });
    dw.ats     = decl_b(b, nm.f("df_ats"),  RAD_F32, { qr, dqs(qd) });
    dw.ffq     = decl_b(b, nm.f("df_ffq"),  dqt,     { qr, dg.n_ff });
    dw.ffs     = decl_b(b, nm.f("df_ffs"),  RAD_F32, { qr, dqs(dg.n_ff) });
    dw.sel_h   = decl_b(b, nm.f("df_selh"), A,       { sr, E });
    dw.tokens  = decl_b(b, nm.f("dflash_tokens"), RAD_I32, { dg.max_seqs, dc.steps() });
    if (!dw.c || !dw.ck || !dw.cv || !dw.x || !dw.h || !dw.h2 || !dw.coef || !dw.q || !dw.k ||
        !dw.v || !dw.attn || !dw.gate_up || !dw.ffn || !dw.srcq || !dw.srcs || !dw.cq || !dw.cs ||
        !dw.h2q || !dw.h2s || !dw.atq || !dw.ats || !dw.ffq || !dw.ffs || !dw.sel_h || !dw.tokens)
        return RAD_E_INVAL;

    RAD_ARCH_TRY(m.df.declare(b, nm, dg, dc, base_layer, m.kv_draft, m.w_tok, "draft",
                              nm.ckpt("language_model.lm_head.weight"), dw));

    const bool head_repl = m.wt_head.replicated && dg.world > 1;
    const int64_t head_vocab = head_repl ? dg.n_vocab_all : dg.n_vocab;
    const int64_t sw = 2 + 2 * LiliCorrEXL3::row_k(lc.k);

    LiliCorrEXL3::Wire& lw = m.lw;
    lw.sel_h  = dw.sel_h;
    lw.c      = dw.c;
    lw.tokens = dw.tokens;
    lw.logits = decl_b(b, nm.f("lili_logits"), RAD_F32, { sr, head_vocab });
    lw.stats  = decl_b(b, nm.f("lili_stats"),  RAD_F32, { sr, sw });
    if (!head_repl && dg.world > 1)
        lw.sgath = decl_b(b, nm.f("lili_sgath"), RAD_F32, { sr, (int64_t)dg.world * sw });
    lw.pas    = decl_b(b, nm.f("lili_pas"),   A,       { sr, lc.hs });
    lw.cand   = decl_b(b, nm.f("lili_cand"),  RAD_I32, { lr });
    lw.feat   = decl_b(b, nm.f("lili_feat"),  A,       { lr, lc.hs });
    lw.hh     = decl_b(b, nm.f("lili_hh"),    A,       { lr, lc.hs });
    lw.emb    = decl_b(b, nm.f("lili_emb"),   A,       { lr, E });
    lw.y      = decl_b(b, nm.f("lili_y"),     A,       { lr, lc.hs });
    lw.qkv    = decl_b(b, nm.f("lili_qkv"),   A,       { lr, 3 * lc.hs });
    lw.att    = decl_b(b, nm.f("lili_att"),   A,       { lr, lc.hs });
    lw.up     = decl_b(b, nm.f("lili_up"),    A,       { lr, lc.mlp });
    lw.ups    = decl_b(b, nm.f("lili_ups"),   A,       { lr, lc.mlp });
    lw.cat    = decl_b(b, nm.f("lili_cat"),   A,       { lr, 3 * lc.hs });
    lw.fh     = decl_b(b, nm.f("lili_fh"),    A,       { lr, lc.hs });
    lw.fhs    = decl_b(b, nm.f("lili_fhs"),   A,       { lr, lc.hs });
    lw.edges  = decl_b(b, nm.f("lili_edges"), A,       { lr, 2 * lc.fdim });
    lw.anc    = decl_b(b, nm.f("lili_anc"),   A,       { dg.max_seqs, E });
    lw.ast    = decl_b(b, nm.f("lili_ast"),   A,       { dg.max_seqs, lc.hs });
    lw.an     = decl_b(b, nm.f("lili_an"),    A,       { dg.max_seqs, lc.hs });
    lw.aout   = decl_b(b, nm.f("lili_aout"),  A,       { dg.max_seqs, lc.fdim });
    if (!lw.logits || !lw.stats || (!head_repl && dg.world > 1 && !lw.sgath) || !lw.pas ||
        !lw.cand || !lw.feat || !lw.hh || !lw.emb || !lw.y || !lw.qkv || !lw.att || !lw.up ||
        !lw.ups || !lw.cat || !lw.fh || !lw.fhs || !lw.edges || !lw.anc || !lw.ast || !lw.an ||
        !lw.aout)
        return RAD_E_INVAL;

    RAD_ARCH_TRY(m.lili.declare(b, nm, dg, lc, &m.wt_head, m.w_tok, "draft", lw));
    m.have_df = true;

    RadDrafterDecl drf{};
    drf.name           = "lilicorr";
    drf.kind           = RAD_DRAFT_BLOCK;
    drf.depth          = ctx->max_spec;
    drf.block          = dc.block;
    drf.proposal       = dw.tokens;
    drf.proposal_pitch = dc.steps();
    drf.window         = dc.window;
    drf.mask_token     = (int32_t)rad_meta_geti(
        meta, "draft.dflash_config.mask_token_id", rad_meta_geti(meta, "draft.mask_token_id", -1));
    if (drf.mask_token < 0) {
        fprintf(stderr, "radiance: nemotronh_exl3: LiLiCorr checkpoint lacks mask_token_id\n");
        return RAD_E_FORMAT;
    }
    RAD_ARCH_TRY(rad_declare_drafter(b, &drf));
    rad_note(b, "LiLiCorr drafter: %lld layers at %d..%d, %lld heads / %lld kv%s x %lld, "
                "ffn %lld, %s window %lld, %d taps; %lld x %lld lattice proposes %lld tokens",
             (long long)dg.n_layer, base_layer, base_layer + (int)dg.n_layer - 1,
             (long long)dg.n_head, (long long)dg.n_head_kv,
             dg.world > dg.n_head_kv_all ? " (replicated)" : "", (long long)dg.head_dim,
             (long long)dg.n_ff, dc.causal ? "causal" : "non-causal", (long long)dc.window,
             m.n_taps, (long long)lc.steps, (long long)lc.k, (long long)dc.steps());
    return RAD_OK;
}

static int probe(const RadModelMeta* meta, RadArchProbe* out) {
    if (!meta || !out) return RAD_E_INVAL;
    out->shape_probe_ok = 1;
    out->chain_pays = RAD_CHAIN_ALWAYS;
    out->control_vector_ok = 1;
    const char* da = rad_meta_gets(meta, "draft.architectures", "");
    if (da && std::strstr(da, "LiLiCorr")) {
        const long long bs = rad_meta_geti(
            meta, "draft.block_size", rad_meta_geti(meta, "draft.dflash_config.block_size", 8));
        out->draft_depth = bs > 1 ? (int)(bs - 1) : 7;
        out->draft_depth_fixed = 1;
    }
    if (Radio::present(meta)) {
        const double r = rad_meta_getf(meta, "downsample_ratio", 0.0);
        const int64_t mg = r > 0.0 ? (int64_t)std::llround(1.0 / r) : 0;
        out->enc_merge = mg * mg;
    }
    return RAD_OK;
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

    Exl3ActScope act_scope(meta, "nemotronh_exl3");
    Model& m = *holder;
    Geom& g = m.g;
    Shape& s = m.s;
    m.nm = Names(ctx->scope);
    Names& nm = m.nm;

    RAD_ARCH_TRY(read_shape(meta, s));
    const int world = ctx->world_size ? ctx->world_size : 1;
    if (world != 1 && world != 2 && world != 4) {
        fprintf(stderr, "radiance: nemotronh_exl3: --tp %d is unsupported; supports 1, 2 or 4 "
                        "ranks\n", world);
        return RAD_E_UNSUPPORTED;
    }
    if (s.heads % world || s.groups % world ||
        ((s.heads / world) * s.head_dim) % MambaEXL3::kNormGroup) {
        fprintf(stderr, "radiance: nemotronh_exl3: %lld Mamba heads in %lld groups do not split "
                        "over %d ranks in whole %lld-wide norm groups\n",
                (long long)s.heads, (long long)s.groups, world,
                (long long)MambaEXL3::kNormGroup);
        return RAD_E_UNSUPPORTED;
    }
    if (ctx->max_spec > 31) {
        fprintf(stderr, "radiance: nemotronh_exl3: Mamba-2 verify stores at most 32 anchor "
                        "states; --num-speculative-tokens is at most 31\n");
        return RAD_E_UNSUPPORTED;
    }
    RAD_ARCH_TRY(geom_from(g, meta, ctx, "bf16", RAD_BF16));
    if (g.n_embd % 128 != 0 || s.latent % 128 != 0 || g.q_dim() % 128 != 0 ||
        g.kv_dim() % 128 != 0) {
        fprintf(stderr, "radiance: nemotronh_exl3: n_embd %lld, latent %lld, q_dim %lld, "
                        "kv_dim %lld must be multiples of 128\n",
                (long long)g.n_embd, (long long)s.latent, (long long)g.q_dim(),
                (long long)g.kv_dim());
        return RAD_E_SHAPE;
    }

    /* Probe routed MoE encodings across all kMoe layers; refuse non-EXL3 experts. */
    std::vector<MoeQEXL3::Src> msrc((size_t)s.n_layer);
    const int64_t moe_rows = std::min<int64_t>(g.max_tok, 2048);
    for (int l = 0; l < (int)s.n_layer; ++l) {
        if (s.kind[(size_t)l] != kMoe) continue;
        const char* mx = nm.ckpt("language_model.backbone.layers.%d.mixer", l);
        MoeQEXL3::Src& ms = msrc[(size_t)l];
        MoeQEXL3::Config& c = ms.cfg;
        const int64_t ne_all = s.experts[(size_t)l], ff = s.ff[(size_t)l];
        if (ne_all % world != 0) {
            fprintf(stderr, "radiance: nemotronh_exl3: layer %d has %lld experts, not divisible "
                            "by world %d\n", l, (long long)ne_all, world);
            return RAD_E_UNSUPPORTED;
        }
        const int64_t ne_local = ne_all / world;
        if (ne_local < 2 || ne_local % 2 != 0) {
            fprintf(stderr, "radiance: nemotronh_exl3: layer %d holds %lld local experts; requires "
                            "an even count >= 2 for parity tables\n", l, (long long)ne_local);
            return RAD_E_UNSUPPORTED;
        }
        if (ff % 128 != 0) {
            fprintf(stderr, "radiance: nemotronh_exl3: layer %d moe_intermediate_size %lld is not "
                            "a multiple of 128\n", l, (long long)ff);
            return RAD_E_SHAPE;
        }
        c.n_expert = ne_local;
        c.n_expert_all = ne_all;
        c.expert_base = (int64_t)g.rank * ne_local;
        c.probed_expert = c.expert_base;
        c.top_k = s.top_k[(size_t)l];
        c.n_ff_exp = ff;
        c.sigmoid_router = 1;
        c.route_scale = s.route_scale;
        c.norm_topk = nh_geti(meta, "norm_topk_prob", 1) != 0;
        c.ungated = 1;
        c.router_k = g.n_embd;
        c.no_reduce = 1;
        c.rows = moe_rows;
        ms.router = nm.ckpt("%s.gate.weight", mx);
        ms.router_bias = nm.ckpt("%s.gate.e_score_correction_bias", mx);
        ms.experts = nm.ckpt("%s.experts", mx);
        RAD_ARCH_TRY(MoeQEXL3::probe(b, nm, l, ms, &c));
        if (c.expert_bf16 || !c.expert_exl3i) {
            fprintf(stderr, "radiance: nemotronh_exl3: layer %d experts are not EXL3-V3 exl3i "
                            "records\n", l);
            return RAD_E_UNSUPPORTED;
        }
    }

    int64_t sh_lo = 0, sh_hi = 0, sh_w = s.ff_shared / world;
    if (s.ff_shared > 0) {
        const int64_t sb = s.ff_shared / RAD_SCALE_GROUP;
        if (sb % world) {
            slice_of(sb, world, g.rank, 0, &sh_lo, &sh_hi);
            sh_lo *= RAD_SCALE_GROUP;
            sh_hi *= RAD_SCALE_GROUP;
            sh_w = sh_hi - sh_lo;
        }
    }
    const int64_t sh_tot = sh_hi > 0 ? s.ff_shared : 0;

    /* Shared activation buffers and AQ scratch. */
    const int64_t T = g.max_tok, E = g.n_embd;
    const int64_t H = s.heads / world, W = H * s.head_dim, GN = (s.groups / world) * s.state;
    auto bf = [&](const char* n, std::initializer_list<int64_t> shp) {
        return decl_b(b, nm.f("%s", n), RAD_BF16, shp);
    };

    m.b_x = bf("residual", { T, E });
    m.b_h = bf("normed", { T, E });
    m.b_hout = bf("logit_input", { g.max_logit_rows, E });
    m.b_proj_on = HcProject::declare_mask(b, nm.f("projection_on"), g, ctx->cvec);

    m.aq.name = nm.f("aq");
    m.aq.rows = T;
    m.aq.width = exl3_aq_row_width({ { E, 3 } });
    m.aq.name_xb = nm.f("aq_xb");
    m.aq.rows_xb = std::min<int64_t>(T, EXL3I_AQ_XB_ISSUE_ROWS);
    m.aq.width_xb = exl3_aq_xb_row_width({ { E, 3 } });

    m.mw.x = m.b_x;
    m.mw.h = m.b_h;
    m.mw.z = bf("ssm_z", { T, W });
    m.mw.xbc = bf("ssm_xbc", { T, W + 2 * GN });
    m.mw.conv = bf("ssm_conv", { T, W + 2 * GN });
    m.mw.dt = bf("ssm_dt", { T, H });
    m.mw.y = bf("ssm_y", { T, W });
    m.mw.core_out = bf("ssm_out", { T, W });
    m.mw.aq = &m.aq;

    m.aw.x = m.b_x;
    m.aw.h = m.b_h;
    m.aw.q = bf("attn_q", { T, g.q_dim() });
    m.aw.k = bf("attn_k", { T, g.kv_dim() });
    m.aw.v = bf("attn_v", { T, g.kv_dim() });
    m.aw.attn = bf("attn_out", { T, g.q_dim() });
    m.aw.aq = &m.aq;

    m.ew.x = m.b_x;
    m.ew.h = m.b_h;
    m.ew.lat = bf("latent", { T, s.latent });
    m.ew.aq = &m.aq;
    if (sh_w > 0) {
        m.ew.sup = bf("shared_up", { T, sh_w });
        m.ew.sff = bf("shared_ff", { T, sh_w });
        m.ew.sout = bf("shared_out", { T, E });
    }
    if (!m.b_x || !m.b_h || !m.b_hout || !m.mw.z || !m.mw.xbc || !m.mw.conv || !m.mw.dt ||
        !m.mw.y || !m.mw.core_out || !m.aw.q || !m.aw.k || !m.aw.v || !m.aw.attn || !m.ew.lat ||
        (sh_w > 0 && (!m.ew.sup || !m.ew.sff || !m.ew.sout)))
        return RAD_E_INVAL;

    for (int64_t l = 0; l < s.n_layer; ++l) {
        if (s.kind[(size_t)l] != kMoe) continue;
        const MoeQEXL3::Config& c = msrc[(size_t)l].cfg;
        const auto key = std::make_tuple(c.n_expert_all, c.n_ff_exp, c.top_k);
        if (m.classes.count(key)) continue;
        const int64_t F = c.n_ff_exp, k = c.top_k, rows = c.rows;
        char tag[64];
        std::snprintf(tag, sizeof tag, "e%lldf%lldk%lld", (long long)c.n_expert_all, (long long)F,
                      (long long)k);
        MoeQEXL3::Wire w{};
        w.logits = decl_b(b, nm.f("%s.router_logits", tag), RAD_F32, { T, c.n_expert_all });
        w.ids    = decl_b(b, nm.f("%s.expert_ids", tag), RAD_I32, { T, k });
        w.ew     = decl_b(b, nm.f("%s.expert_weights", tag), RAD_F32, { T, k });
        w.eoff   = decl_b(b, nm.f("%s.expert_offsets", tag), RAD_I32, { c.n_expert + 1 });
        w.ecnt   = decl_b(b, nm.f("%s.expert_counts", tag), RAD_I32, { c.n_expert },
                          RAD_BUF_PERSIST);
        w.sorted = decl_b(b, nm.f("%s.expert_sorted", tag), RAD_I32, { rows * k });
        w.edn    = decl_b(b, nm.f("%s.expert_down", tag), RAD_BF16, { rows * k, s.latent });
        if (!w.logits || !w.ids || !w.ew || !w.eoff || !w.ecnt || !w.sorted || !w.edn)
            return RAD_E_INVAL;
        m.classes[key] = w;
    }

    /* KV cache groups. */
    {
        RadKVGroupDecl d{};
        d.kind = RAD_KV_FULL;
        d.dtype = rad_kv_cache_dtype(ctx, RAD_BF16);
        d.n_head_kv = g.n_head_kv;
        d.head_dim = g.head_dim;
        m.kv_attn = rad_decl_kv_group(b, nm.f("kv_attn"), &d);
        g.kv_dtype = rad_dtype_name(d.dtype);
        d = {};
        d.kind = RAD_KV_LINEAR;
        d.dtype = RAD_F32;
        d.n_head_kv = s.heads / world;
        d.state_dim[0] = s.head_dim;
        d.state_dim[1] = s.state;
        m.kv_state = rad_decl_kv_group(b, nm.f("kv_ssm"), &d);
        d = {};
        d.kind = RAD_KV_CONV;
        d.dtype = RAD_BF16;
        d.n_head_kv = 1;
        d.head_dim = (s.heads * s.head_dim + 2 * s.groups * s.state) / world;
        d.conv_width = s.conv;
        m.kv_conv = rad_decl_kv_group(b, nm.f("kv_ssm_conv"), &d);
        if (!m.kv_attn || !m.kv_state || !m.kv_conv) return RAD_E_INVAL;
    }

    /* Vocabulary edges: token_embd stays BF16; output.weight accepts BF16 or exl3i (natural/R16). */
    RAD_ARCH_TRY(map_copy(b, nm.f("token_embd.weight"),
                          nm.ckpt("language_model.backbone.embeddings.weight")));
    RAD_ARCH_TRY(check_not_exl3i(b, nm.f("token_embd.weight")));
    RAD_ARCH_TRY(map_copy(b, nm.f("output.weight"), nm.ckpt("language_model.lm_head.weight")));
    RAD_ARCH_TRY(map_copy(b, nm.f("output_norm.weight"),
                          nm.ckpt("language_model.backbone.norm_f.weight")));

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

    m.op_embed = rw(b, RAD_OP(b, "embed_lookup",
                              RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n_embd", E),
                                         RAD_INT("n_vocab", g.n_vocab), RAD_STR("dtype", "bf16"),
                                         RAD_INT("vocab_offset", g.vocab_off)),
                              RAD_WEIGHTS(m.w_tok)),
                    {}, { m.b_x });
    m.op_embed_ar = decl_ar(b, g, m.b_x, /*exact=*/true);
    if (!m.op_embed || (world > 1 && !m.op_embed_ar)) return RAD_E_INVAL;

    /* Vision tower (BF16 C-RADIO v4-H) with clean text-only fallback if weights are absent. */
    RAD_ARCH_TRY(m.radio.declare(b, meta, ctx, nm, E, (int)s.n_layer));
    if (m.radio.on) RAD_ARCH_TRY(m.media.declare(b, T, E, m.b_x));

    /* Drafter anchor taps when speculating with LiLiCorr. */
    if (ctx->max_spec > 0) {
        const char* da = rad_meta_gets(meta, "draft.architectures", "");
        if (da && std::strstr(da, "LiLiCorr")) {
            const char* tids = rad_meta_gets(meta, "draft.dflash_config.target_layer_ids",
                                             rad_meta_gets(meta, "draft.target_layer_ids", nullptr));
            m.n_taps = parse_layer_ids(tids, s.n_layer, m.tap_layer, Model::MAX_TAPS);
            if (m.n_taps <= 0) {
                fprintf(stderr, "radiance: nemotronh_exl3: LiLiCorr drafter names no valid "
                                "target_layer_ids\n");
                return RAD_E_UNSUPPORTED;
            }
            m.b_dfsrc = decl_b(b, nm.f("dflash_src"), RAD_BF16, { T, (int64_t)m.n_taps * E });
            m.op_tap = cast_op(b, T, E, "bf16", "bf16", m.b_x, m.b_dfsrc);
            if (!m.b_dfsrc || !m.op_tap) return RAD_E_INVAL;
        }
    }

    m.layers.resize((size_t)s.n_layer);
    for (int l = 0; l < (int)s.n_layer; ++l) {
        Layer& lay = m.layers[(size_t)l];
        lay.kind = s.kind[(size_t)l];
        const char* pre = nm.ckpt("language_model.backbone.layers.%d", l);
        const char* mx = nm.ckpt("%s.mixer", pre);
        if (lay.kind == kMamba) {
            RAD_ARCH_TRY(lay.mamba.declare(b, nm, g, s, l, m.mw, pre, mx, m.kv_state, m.kv_conv));
        } else if (lay.kind == kAttn) {
            RAD_ARCH_TRY(lay.attn.declare(b, nm, g, l, m.kv_attn, m.aw, pre, mx));
        } else {
            LatentMoeEXL3::Wire ew = m.ew;
            const MoeQEXL3::Config& c = msrc[(size_t)l].cfg;
            ew.moe = m.classes[std::make_tuple(c.n_expert_all, c.n_ff_exp, c.top_k)];
            RAD_ARCH_TRY(lay.moe.declare(b, nm, g, s, l, ew, pre, mx, msrc[(size_t)l],
                                         sh_lo, sh_hi, sh_w, sh_tot));
        }
        RAD_ARCH_TRY(lay.proj.declare(b, nm.f("blk.%d.proj", l), g, l, ctx->cvec,
                                      m.b_proj_on, m.b_x, 1));
    }

    /* Final norm, gather, logits. */
    m.defer_add = exl3_fuse_on(EXL3_FUSE_ADDNORM) && rad_op_declared(b, "add_rmsnorm");
    m.op_final_norm = rw(b, RAD_OP(b, "rmsnorm",
                                   RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", E),
                                              RAD_F64("eps", g.eps), RAD_F64("wadd", g.wadd),
                                              RAD_STR("dtype", g.dtype)),
                                   RAD_WEIGHTS(m.w_out_norm)),
                         { m.b_x }, { m.b_h });
    m.op_final_addnorm = decl_addnorm(b, g, g.wadd, m.w_out_norm, m.b_x, m.b_h);
    if (m.defer_add)
        m.op_final_add = rw(b, RAD_OP(b, "add",
                                      RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", E),
                                                 RAD_STR("dtype", g.dtype)),
                                      RAD_NOWEIGHTS),
                            { m.b_x, m.b_h }, { m.b_x });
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

    if (m.n_taps > 0) RAD_ARCH_TRY(declare_lilicorr(b, meta, ctx, m, (int)s.n_layer));

    int64_t n_m = 0, n_e = 0, n_a = 0;
    for (Kind k : s.kind) (k == kMamba ? n_m : k == kMoe ? n_e : n_a) += 1;
    rad_note(b, "Nemotron-H (nemotronh_exl3): TP%d, %lld blocks (%lld Mamba-2, %lld latent MoE, "
                "%lld NoPE attention), vision %s, drafter %s",
             world, (long long)s.n_layer, (long long)n_m, (long long)n_e, (long long)n_a,
             m.radio.on ? "C-RADIO" : "text-only", m.have_df ? "LiLiCorr" : "none");
    return RAD_OK;
}

static void step(RadCtx* c, const RadBatch* batch) {
    if (!c || !batch) return;
    const int rank = rad_rank(c);
    const int slot = rad_slot(c);
    if (rank < 0 || rank >= MAX_RANKS || slot < 0 || slot >= MAX_SLOTS || !g_models[slot]) {
        rad_step_fail(c, "nemotronh_exl3: rank or slot out of range or not declared");
        return;
    }
    const Model& m = *g_models[slot];
    const int64_t T = batch->n_tok, E = m.g.n_embd;

    if (batch->enc) {
        m.radio.step(c, batch);
        return;
    }
    if (batch->draft_pass) {
        if (!m.have_df) {
            rad_step_fail(c, "nemotronh_exl3: drafter pass requested, and no drafter is declared");
            return;
        }
        if (batch->draft_pass > 0) {
            m.df.step(c, batch);
            m.lili.step(c, batch);
        } else {
            m.df.context(c, batch);
        }
        return;
    }

    RAD_ISSUE_N(c, m.op_embed, T, praw(batch->token_ids, RAD_I32, T), RAD_W(m.w_tok),
                brows(m.b_x, T));
    m.media.step(c, batch, m.b_x, T);
    if (m.op_embed_ar) RAD_ISSUE_N(c, m.op_embed_ar, T * E, brows(m.b_x, T), RAD_NONE);

    bool pend = false;
    for (size_t li = 0; li < m.layers.size(); ++li) {
        const Layer& l = m.layers[li];
        bool tap = false;
        for (int t = 0; t < m.n_taps; ++t) tap = tap || m.tap_layer[t] == (int)li;
        const bool defer = m.defer_add && !tap && !l.proj.steered();
        if (l.kind == kMamba)      l.mamba.step(c, batch, pend, defer);
        else if (l.kind == kAttn)  l.attn.step(c, batch, pend, defer);
        else                       l.moe.step(c, batch, pend, defer);
        pend = defer;
        l.proj.step(c, batch, 0, T);
        for (int t = 0; t < m.n_taps; ++t) {
            if (m.tap_layer[t] == (int)li)
                RAD_ISSUE(c, m.op_tap, brows(m.b_x, T), bcol(m.b_dfsrc, (int64_t)t * E, E, T));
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

}  /* namespace nemotronh_exl3 */

#ifndef RAD_ARCH_NO_EXPORTS
static const RadPluginInfo kPluginInfo = {
    RAD_PLUGIN_ARCH,
    "nemotronh_exl3",
    "0.1.0",
    "Nemotron-H (nemotron_h_omni/puzzle): Mamba-2, latent relu2 MoE, NoPE attention (EXL3-V3)",
    ""
};

RAD_PLUGIN_ABI_LAYOUT_EXPORT
RAD_ARCH_PROBE(nemotronh_exl3)
RAD_ARCH_MULTI_INSTANCE()

extern "C" {

uint32_t rad_plugin_abi_version(void) { return RAD_ABI_VERSION; }
const RadPluginInfo* rad_plugin_info(void) { return &kPluginInfo; }
const char* rad_arch_id(void) { return "nemotronh"; }
const char* rad_arch_quant(void) { return "exl3"; }
int rad_arch_serves_imports(void) { return 0; }
int rad_arch_declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    return nemotronh_exl3::declare(b, meta, ctx);
}
void rad_arch_step(RadCtx* c, const RadBatch* batch) {
    nemotronh_exl3::step(c, batch);
}

}  /* extern "C" */
#endif
