/* rad_block_bailing_mtp_exl3.h -- Ling-3.0 serial MTP draft head over EXL3-V3 layers.
 *
 * Derived from arch/common/rad_block_glm_mtp.h: keeps enorm, hnorm, eh_proj, final_layernorm,
 * and the serial drafter declaration, and routes the head logits through decl_exl3_proj over
 * the trunk's Exl3DenseWeight lm_head (with logits_gemm fallback when lm_head is BF16).
 */
#ifndef RAD_BLOCK_BAILING_MTP_EXL3_H
#define RAD_BLOCK_BAILING_MTP_EXL3_H

#include <arch/rad_arch.h>
#include <arch/rad_block_vit.h>
#include <arch/rad_linear.h>
#include "exl3_dense_op.h"
#include "exl3_fuse.h"

namespace bailing_exl3 {

using namespace rad::arch;
using namespace rad::exl3;

struct BailingMtpExl3 {
    struct Wire {
        rad_buf final_hidden = 0, logits = 0;
        rad_weight token = 0;
        rad_weight tok_suh = 0, tok_svh = 0;
        int tok_m = 0, tok_cb = 0, tok_r16 = 0;
        const Exl3DenseWeight* head = nullptr;
        int64_t head_vocab = 0;
        Exl3AqBuf* aq = nullptr;
    };

    static constexpr int kDepth = 3;
    int64_t     width = 2560;
    const char* prefix = "model.layers.42";
    int         layer = 42;
    const char* norm_src = "final_layernorm.weight";
    Geom g{};
    Wire w{};
    rad_buf x = 0, hidden = 0, embedding = 0, concat = 0;
    rad_weight en = 0, hn = 0, norm = 0;
    Exl3DenseWeight wt_eh{};
    rad_op op_prev = 0, op_embed = 0, op_embed_ar = 0, op_en = 0, op_hn = 0, op_eh = 0;
    rad_op op_residual = 0, op_select = 0, op_back = 0;
    rad_op op_add = 0, op_addnorm = 0, op_arn = 0, op_norm = 0, op_head = 0;
    MediaRows mrows{};

    int declare_inputs(RadBuilder* b, Names& nm, const Geom& geom, const Wire& wire, bool media) {
        g = geom;
        w = wire;
        if (!b || !w.final_hidden || !w.logits || !w.token || !w.head || w.head_vocab <= 0 ||
            g.max_spec < 1)
            return RAD_E_INVAL;
        const int64_t E = width;
        x = decl_b(b, nm.f("mtp.x"), RAD_BF16, { g.max_tok, E });
        hidden = decl_b(b, nm.f("mtp.hidden"), RAD_BF16, { g.max_tok, E }, RAD_BUF_PERSIST);
        embedding = decl_b(b, nm.f("mtp.embedding"), RAD_BF16, { g.max_tok, E });
        concat = decl_b(b, nm.f("mtp.concat"), RAD_BF16, { g.max_tok, 2 * E });
        const char* pre = prefix;
        auto gain = [&](const char* n, const char* src) {
            const char* name = nm.f("mtp.%s", n);
            if (map_copy(b, name, nm.ckpt("%s.%s", pre, src)) < 0) return (rad_weight)0;
            return decl_w(b, name, RAD_F32, { E }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                          grp_layer(layer));
        };
        en = gain("enorm.weight", "enorm.weight");
        hn = gain("hnorm.weight", "hnorm.weight");
        norm = gain("output_norm.weight", norm_src);
        RAD_ARCH_TRY(map_copy(b, nm.f("mtp.eh_proj.weight"), nm.ckpt("%s.eh_proj.weight", pre)));
        RAD_ARCH_TRY(decl_exl3_weight(b, nm.f("mtp.eh_proj.weight"), E, 2 * E, RAD_SHARD_NONE,
                                      grp_layer(layer), 0, nullptr, &wt_eh, g.world));
        if (!x || !hidden || !embedding || !concat || !en || !hn || !norm)
            return RAD_E_INVAL;
        op_prev = rw(b,
                     RAD_OP(b, "gather_rows",
                            RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", E),
                                       RAD_STR("dtype", "bf16")),
                            RAD_NOWEIGHTS),
                     { w.final_hidden }, { hidden });
        if (w.tok_m > 0) {
            const rad_weight ew[3] = { w.token, w.tok_suh, w.tok_svh };
            op_embed = rw(b,
                          RAD_OP(b, "embed_exl3i",
                                 RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n_embd", E),
                                            RAD_INT("n_vocab", g.n_vocab_all),
                                            RAD_INT("m", w.tok_m),
                                            RAD_STR("codebook", exl3i_codebook_name(w.tok_cb)),
                                            RAD_INT("r16", w.tok_r16)),
                                 ew, 3),
                          {}, { embedding });
        } else {
            op_embed = rw(b,
                          RAD_OP(b, "embed_lookup",
                                 RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n_embd", E),
                                            RAD_INT("n_vocab", g.n_vocab), RAD_STR("dtype", "bf16"),
                                            RAD_INT("vocab_offset", g.vocab_off)),
                                 RAD_WEIGHTS(w.token)),
                          {}, { embedding });
        }
        if (media) RAD_ARCH_TRY(mrows.declare(b, g.max_tok, E, embedding));
        if (g.world > 1 && w.tok_m == 0)
            op_embed_ar = decl_all_reduce_exact(b, g, embedding, E, g.max_tok, "bf16");
        op_en = rmsnorm(b, en, embedding, concat);
        op_hn = rmsnorm(b, hn, hidden, concat);
        /* Single-consumer eh_proj has no fusable pre-op: skip Exl3Aq so decode stays 1-launch DOT. */
        op_eh = decl_exl3_proj(b, g.max_tok, E, 2 * E, g.dtype, wt_eh, concat, x);
        return op_prev && op_embed && op_en && op_hn && op_eh &&
               (g.world == 1 || w.tok_m > 0 || op_embed_ar)
                   ? RAD_OK
                   : RAD_E_INVAL;
    }

    int declare_join(RadBuilder* b, rad_buf y) {
        op_residual = rw(b,
                         RAD_OP(b, "add",
                                RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", width),
                                           RAD_STR("dtype", "bf16")),
                                RAD_NOWEIGHTS),
                         { x, y }, { x });
        op_select = rw(b,
                       RAD_OP(b, "gather_rows",
                              RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows), RAD_INT("n", width),
                                         RAD_STR("dtype", "bf16")),
                              RAD_NOWEIGHTS),
                       { x }, { hidden });
        op_back = cast(b, hidden, x);
        return op_residual && op_select && op_back ? RAD_OK : RAD_E_INVAL;
    }

    /* `delta`: when non-zero, the draft MoE left its delta in `delta` (and on TP2 exact wire,
     * its all_reduce too if op_arn resolves). Writes the normed hidden directly into `hidden`.
     * Keep op_head without Exl3Aq because lm_head may use r16 row order (nt.c refuses r16 + aq past T > 8). */
    int declare_head(RadBuilder* b, rad_buf delta = 0) {
        op_norm = rmsnorm(b, norm, x, hidden);
        if (delta) {
            op_add = rw(b,
                        RAD_OP(b, "add",
                               RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", width),
                                          RAD_STR("dtype", "bf16")),
                               RAD_NOWEIGHTS),
                        { x, delta }, { x });
            if (exl3_fuse_on(EXL3_FUSE_ADDNORM) && rad_op_declared(b, "add_rmsnorm")) {
                const rad_op o = RAD_OP(b, "add_rmsnorm",
                                        RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", width),
                                                   RAD_F64("eps", g.eps), RAD_STR("dtype", "bf16"),
                                                   RAD_F64("wadd", g.wadd)),
                                        RAD_WEIGHTS(norm));
                if (o && rad_op_resolved(b, o))
                    op_addnorm = rw(b, o, { x, delta }, { x, hidden });
            }
            if (g.world == 2 && exl3_fuse_on(EXL3_FUSE_ADDNORM) &&
                rad_op_declared(b, "ar_rmsnorm")) {
                const rad_op o = RAD_OP(b, "ar_rmsnorm",
                                        RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", width),
                                                   RAD_F64("eps", g.eps),
                                                   RAD_INT("world_size", g.world),
                                                   RAD_STR("dtype", "bf16"),
                                                   RAD_F64("wadd", g.wadd)),
                                        RAD_WEIGHTS(norm));
                if (o && rad_op_resolved(b, o))
                    op_arn = rw(b, o, { delta, x }, { delta, x, hidden });
            }
        }
        if (w.head->is_exl3) {
            op_head = decl_exl3_proj(b, g.max_logit_rows, w.head_vocab, width, g.dtype, *w.head,
                                     hidden, w.logits);
        } else {
            op_head = rw(b,
                         RAD_OP(b, "logits_gemm",
                                RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows),
                                           RAD_INT("n_vocab", g.n_vocab), RAD_INT("n_embd", width),
                                           RAD_STR("dtype", "bf16")),
                                RAD_WEIGHTS(w.head->w_bf16)),
                         { hidden }, { w.logits });
        }
        if (!op_norm || !op_head || (delta && !op_add)) return RAD_E_INVAL;
        RadDrafterDecl dd{};
        dd.name = "mtp";
        dd.kind = RAD_DRAFT_SERIAL;
        dd.depth = g.max_spec;
        dd.mask_token = -1;
        return rad_declare_drafter(b, &dd);
    }

    static int64_t head_rows(const RadBatch* batch) {
        return batch->draft_pass < 0 ? batch->n_draft_out : batch->n_tok;
    }

    void step_inputs(RadCtx* c, const RadBatch* batch) const {
        const int64_t T = batch->n_tok;
        if (batch->draft_pass < 0 && batch->n_out > 0)
            RAD_ISSUE_N(c, op_prev, batch->n_out, RAD_B(w.final_hidden),
                        praw(batch->out_ids, RAD_I32, batch->n_out), brows(hidden, batch->n_out));
        if (w.tok_m > 0)
            RAD_ISSUE_N(c, op_embed, T, praw(batch->token_ids, RAD_I32, T), RAD_W(w.token),
                        RAD_W(w.tok_suh), RAD_W(w.tok_svh), brows(embedding, T));
        else
            RAD_ISSUE_N(c, op_embed, T, praw(batch->token_ids, RAD_I32, T), RAD_W(w.token),
                        brows(embedding, T));
        mrows.step(c, batch, embedding, T);
        if (op_embed_ar) RAD_ISSUE_N(c, op_embed_ar, T * width, brows(embedding, T), RAD_NONE);
        RAD_ISSUE_N(c, op_en, T, brows(embedding, T), RAD_W(en), bcol(concat, 0, width, T));
        RAD_ISSUE_N(c, op_hn, T, brows(hidden, T), RAD_W(hn), bcol(concat, width, width, T));
        issue_exl3_proj(c, op_eh, T, wt_eh, concat, x);
    }

    void step_join(RadCtx* c, const RadBatch* batch, rad_buf y) const {
        const int64_t T = batch->n_tok, L = head_rows(batch);
        RAD_ISSUE_N(c, op_residual, T, brows(x, T), brows(y, T), brows(x, T));
        if (batch->draft_pass < 0) {
            RAD_ISSUE_N(c, op_select, L, RAD_B(x), praw(batch->draft_out_ids, RAD_I32, L),
                        brows(hidden, L));
            RAD_ISSUE_N(c, op_back, L, brows(hidden, L), brows(x, L));
        }
    }

    void step_head(RadCtx* c, const RadBatch* batch, rad_buf delta = 0, bool pend = false) const {
        const int64_t L = head_rows(batch);
        if (delta && op_arn && ar_wire_is_exact(g, L)) {
            RAD_ISSUE_N(c, op_arn, L, brows(delta, L), brows(x, L), RAD_W(norm), brows(hidden, L));
        } else if (delta && pend && op_addnorm) {
            RAD_ISSUE_N(c, op_addnorm, L, brows(x, L), brows(delta, L), RAD_W(norm),
                        brows(hidden, L));
        } else {
            if (delta && pend)
                RAD_ISSUE_N(c, op_add, L, brows(x, L), brows(delta, L), brows(x, L));
            RAD_ISSUE_N(c, op_norm, L, brows(x, L), RAD_W(norm), brows(hidden, L));
        }
        issue_exl3_proj(c, op_head, L, *w.head, hidden, w.logits);
    }

private:
    rad_op rmsnorm(RadBuilder* b, rad_weight gain, rad_buf in, rad_buf out_buf) const {
        return rw(b,
                  RAD_OP(b, "rmsnorm",
                         RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", width),
                                    RAD_F64("eps", g.eps), RAD_STR("dtype", "bf16")),
                         RAD_WEIGHTS(gain)),
                  { in }, { out_buf });
    }
    rad_op cast(RadBuilder* b, rad_buf in, rad_buf out_buf) const {
        return cast_op(b, g.max_tok, width, "bf16", "bf16", in, out_buf);
    }
};

}  /* namespace bailing_exl3 */

#endif /* RAD_BLOCK_BAILING_MTP_EXL3_H */
