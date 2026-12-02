/* ricursive_exl3_test.cpp -- host unit test for ricursive_exl3 (RicursiveForCausalLM + DFlash2). */
#define RAD_ARCH_NO_EXPORTS 1
#undef NDEBUG

#include "arch_fakes.h"
#include "exl3i_encoding.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

struct V3Spec {
    int m = 64, cb = EXL3I_CB_MAD, stacked = 0, r16 = 0;
    int64_t rows = 0, cols = 0;
};

static std::unordered_map<std::string, V3Spec> V3_MAP;
static int FORCE_TOK_EXL3I = 0;

static int test_weight_encoding(RadBuilder* b, const char* source, RadEncoding* out,
                                int64_t* shape, uint32_t* rank) {
    if (source) {
        auto it = V3_MAP.find(source);
        if (it != V3_MAP.end()) {
            const V3Spec& w = it->second;
            if (shape) {
                shape[0] = w.rows;
                shape[1] = w.cols;
            }
            if (rank) *rank = 2;
            return w.r16 ? exl3i_encoding_make_r16(w.m, w.cb, w.stacked, w.rows, w.cols, out)
                         : exl3i_encoding_make(w.m, w.cb, w.stacked, w.rows, w.cols, out);
        }
        if (FORCE_TOK_EXL3I && !std::strcmp(source, "token_embd.weight")) {
            exl3i_encoding_make(64, EXL3I_CB_MAD, 0, 512, 256, out);
            if (shape) { shape[0] = 512; shape[1] = 256; }
            if (rank) *rank = 2;
            return RAD_OK;
        }
    }
    return rad_weight_encoding(b, source, out, shape, rank);
}

#define rad_weight_encoding test_weight_encoding
#include "../ricursive_exl3.cpp"
#undef rad_weight_encoding

namespace {

struct MetaBuild {
    std::vector<std::string> keys, vals;
    std::vector<const char*> kp, vp;
    RadModelMeta m{};

    MetaBuild& set(const std::string& k, const std::string& v) {
        for (size_t i = 0; i < keys.size(); ++i) {
            if (keys[i] == k) {
                vals[i] = v;
                return *this;
            }
        }
        keys.push_back(k);
        vals.push_back(v);
        return *this;
    }

    RadModelMeta* build(int64_t n_layers = 5, int64_t n_embd = 256, int64_t n_head = 20,
                        int64_t n_head_kv = 2, int64_t n_ff = 512, int64_t n_vocab = 512) {
        m = RadModelMeta{};
        m.arch_id = "ricursive";
        m.name = "Ripple-65B-Preview-Test";
        m.quant = "exl3";
        m.n_layers = n_layers;
        m.n_embd = n_embd;
        m.n_head = n_head;
        m.n_head_kv = n_head_kv;
        m.head_dim = 128;
        m.n_ff = n_ff;
        m.n_vocab = n_vocab;
        m.n_ctx_train = 8192;
        m.rms_eps = 1e-6f;
        m.rope_theta = 10000.0f;
        m.rope_scale = 1.0f;

        std::string lt;
        for (int64_t l = 0; l < n_layers; ++l) {
            if (l) lt += " ";
            lt += ((l % 5) == 4) ? "full_attention" : "sliding_attention";
        }
        set("hidden_act", "silu");
        set("attention_bias", "0");
        set("mlp_bias", "0");
        set("tie_word_embeddings", "0");
        set("embed_scale", "16.0");
        set("ffn_clamp_threshold", "20.0");
        set("sliding_window", "1024");
        set("layer_types", lt);
        set("use_valres", "1");
        set("use_gated_attention", "1");
        set("gate_full_precision", "1");

        kp.resize(keys.size());
        vp.resize(vals.size());
        for (size_t i = 0; i < keys.size(); ++i) {
            kp[i] = keys[i].c_str();
            vp[i] = vals[i].c_str();
        }
        m.n_kv = (int)kp.size();
        m.kv_key = kp.data();
        m.kv_val = vp.data();
        return &m;
    }

    RadModelMeta* refresh() {
        kp.resize(keys.size());
        vp.resize(vals.size());
        for (size_t i = 0; i < keys.size(); ++i) {
            kp[i] = keys[i].c_str();
            vp[i] = vals[i].c_str();
        }
        m.n_kv = (int)kp.size();
        m.kv_key = kp.data();
        m.kv_val = vp.data();
        return &m;
    }
};

RadBuildCtx make_ctx(int rank, int world, int64_t max_tok, int max_spec = 0,
                     uint32_t kv_dt = RAD_BF16) {
    RadBuildCtx c{};
    c.rank = rank;
    c.world_size = world;
    c.max_tok = max_tok;
    c.max_seqs = 4;
    c.max_ctx = 4096;
    c.max_spec = max_spec;
    c.kv_dtype = kv_dt;
    return c;
}

void reg_exl3_trunk(MetaBuild& mb, int64_t n_layers, int64_t E, int64_t qd, int64_t kvd,
                    int64_t ff, int64_t vocab, bool a8 = true, bool r16_head = false) {
    V3_MAP.clear();
    auto add = [&](const char* pat, int l, int64_t r, int64_t c, int stk) {
        char buf[96];
        std::snprintf(buf, sizeof buf, pat, l);
        V3_MAP[buf] = V3Spec{ 64, EXL3I_CB_MAD, stk, 0, r, c };
        if (a8) mb.set(std::string("exl3.act.") + buf, "a8g128");
    };
    for (int l = 0; l < (int)n_layers; ++l) {
        add("blk.%d.attn_q.weight", l, qd, E, 0);
        add("blk.%d.attn_k.weight", l, kvd, E, 0);
        add("blk.%d.attn_v.weight", l, kvd, E, 0);
        add("blk.%d.attn_gate.weight", l, qd, E, 0);
        add("blk.%d.attn_output.weight", l, E, qd, 0);
        add("blk.%d.ffn_gate_up.weight", l, 2 * ff, E, 1);
        add("blk.%d.ffn_down.weight", l, E, ff, 0);
    }
    V3_MAP["output.weight"] = V3Spec{ 64, EXL3I_CB_MAD, 0, r16_head ? 1 : 0, vocab, E };
    mb.refresh();
}

const RecParam* param_of(const RecOp& op, const char* key) {
    for (const auto& p : op.p)
        if (p.key == key) return &p;
    return nullptr;
}

int count_op(const RadBuilder& b, const char* name) {
    int n = 0;
    for (const auto& o : b.ops)
        if (o.op == name && o.resolved) ++n;
    return n;
}

void add_dflash2_meta(MetaBuild& mb, int64_t n_vocab, const char* taps = "1 3") {
    mb.set("draft.architectures", "DFlash2DraftModel")
      .set("draft.num_hidden_layers", "5")
      .set("draft.head_dim", "128")
      .set("draft.num_attention_heads", "20")
      .set("draft.num_key_value_heads", "2")
      .set("draft.intermediate_size", "512")
      .set("draft.rms_norm_eps", "1e-06")
      .set("draft.rope_theta", "10000.0")
      .set("draft.vocab_size", std::to_string(n_vocab))
      .set("draft.is_causal", "0")
      .set("draft.sliding_window", "4096")
      .set("draft.use_sliding_window", "1")
      .set("draft.layer_types",
           "sliding_attention sliding_attention sliding_attention sliding_attention full_attention")
      .set("draft.no_rope_layers", "4")
      .set("draft.dflash_config.block_size", "16")
      .set("draft.dflash_config.conv_kernel_size", "4")
      .set("draft.dflash_config.conv_group_size", "16")
      .set("draft.dflash_config.mask_token_id", "100278")
      .set("draft.dflash_config.selector_rank", "64")
      .set("draft.dflash_config.selector_top_k", "32")
      .set("draft.dflash_config.target_layer_ids", taps);
    mb.refresh();
}

void test_bf16_declare_and_step() {
    std::printf("[TEST] bf16 declare and step (valres, 4:1 SWA/NoPE, g_proj, swiglu_clamped)...\n");
    V3_MAP.clear();
    FORCE_TOK_EXL3I = 0;
    MetaBuild mb;
    RadModelMeta* m = mb.build(5, 256, 20, 2, 512, 512);
    {
        RadArchProbe pr{};
        assert(ricursive_exl3::probe(m, &pr) == RAD_OK);
        assert(pr.shape_probe_ok == 1 && pr.chain_pays == RAD_CHAIN_ALWAYS);
    }

    for (uint32_t kv_dt : { RAD_BF16, RAD_I8 }) {
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(0, 1, 256, 0, kv_dt);
        assert(ricursive_exl3::declare(&b, m, &ctx) == RAD_OK);

        assert(b.kv_groups.size() == 2);
        assert(b.kv_groups[0].d.kind == RAD_KV_WINDOW && b.kv_groups[0].d.window == 1024);
        assert(b.kv_groups[1].d.kind == RAD_KV_FULL && b.kv_groups[1].d.window == 0);
        assert(b.kv_groups[0].d.dtype == kv_dt && b.kv_groups[1].d.dtype == kv_dt);
        assert(b.binds.size() == 5);
        for (int l = 0; l < 4; ++l) assert(b.binds[(size_t)l].first == l && b.binds[(size_t)l].second == 1);
        assert(b.binds[4].first == 4 && b.binds[4].second == 2);

        int n_embed = 0, n_valres = 0, n_rope = 0, n_swa = 0, n_full = 0, n_clamp = 0, n_actmul = 0;
        for (const auto& o : b.ops) {
            if (o.op == "embed_lookup") {
                ++n_embed;
                const RecParam* mult = param_of(o, "mult");
                assert(mult && std::fabs(mult->dval - 16.0) < 1e-9);
            } else if (o.op == "valres_lerp") {
                ++n_valres;
                const RecParam* hd = param_of(o, "hidden");
                const RecParam* dt = param_of(o, "dtype");
                assert(hd && hd->ival == 256 && dt && dt->sval == "bf16");
                assert(o.reads.size() == 2 && o.writes.size() == 1);
            } else if (o.op == "rope") {
                ++n_rope;
            } else if (o.op == "attn_paged") {
                const RecParam* win = param_of(o, "window");
                const RecParam* gqa = param_of(o, "gqa");
                const RecParam* kdt = param_of(o, "kv_dtype");
                assert(gqa && gqa->ival == 10);
                assert(kdt && kdt->sval == (kv_dt == RAD_I8 ? "i8" : "bf16"));
                if (win && win->ival == 1024) ++n_swa;
                else if (win && win->ival == 0) ++n_full;
            } else if (o.op == "swiglu_clamped") {
                ++n_clamp;
                const RecParam* lim = param_of(o, "limit");
                assert(lim && std::fabs(lim->dval - 20.0) < 1e-9);
            } else if (o.op == "act_mul") {
                ++n_actmul;
                const RecParam* act = param_of(o, "act");
                assert(act && act->sval == "sigmoid");
            }
        }
        assert(n_embed == 1 && n_valres == 5 && n_rope == 8 && n_swa == 4 && n_full == 1 &&
               n_clamp == 5 && n_actmul == 5);

        const auto dec = rad_fake::kit(b, { 1, 1 }, {});
        const auto pre = rad_fake::kit(b, {}, { 32, 32 });
        const auto mix = rad_fake::kit(b, { 1 }, { 16 });
        for (const auto* k : { dec.get(), pre.get(), mix.get() }) {
            const auto v = rad_fake::run_passes(b, ricursive_exl3::step, { k });
            CHECK_PASSES(b, v);
        }
    }

    /* Fallback sigmoid + mul when act_mul is refused. */
    {
        RadBuilder bf{};
        bf.refuse.insert("act_mul");
        RadBuildCtx ctx = make_ctx(0, 1, 128);
        assert(ricursive_exl3::declare(&bf, m, &ctx) == RAD_OK);
        assert(count_op(bf, "act_mul") == 0);
        const auto dec = rad_fake::kit(bf, { 1 }, {});
        const auto v = rad_fake::run_passes(bf, ricursive_exl3::step, { dec.get() });
        CHECK_PASSES(bf, v);
        int n_sig = 0, n_mul = 0;
        for (const auto& is : v[0]->issues) {
            const auto* o = bf.op_of(is.op);
            if (o && o->op == "sigmoid") ++n_sig;
            if (o && o->op == "mul") ++n_mul;
        }
        assert(n_sig == 5 && n_mul == 5);
    }
}

void test_exl3_v3_aq_and_fuse() {
    std::printf("[TEST] EXL3-V3 AQ (3-plane aq_in + h_buf, sigmoid_mul aq_o, no silu_mul AQ on clamp)...\n");
    FORCE_TOK_EXL3I = 0;
    MetaBuild mb;
    mb.build(5, 256, 20, 2, 512, 512);
    reg_exl3_trunk(mb, 5, 256, 20 * 128, 2 * 128, 512, 512, /*a8=*/true, /*r16_head=*/false);

    RadBuilder b{};
    RadBuildCtx ctx = make_ctx(0, 1, 1024);
    assert(ricursive_exl3::declare(&b, mb.refresh(), &ctx) == RAD_OK);

    int aq_rmsnorm = 0, aq_rmsnorm_res = 0, aq_sigmul = 0, aq_silumul = 0;
    for (const auto& o : b.ops) {
        if (o.op != "exl3i_actq" || !o.resolved) continue;
        const RecParam* pre = param_of(o, "pre");
        const RecParam* pls = param_of(o, "planes");
        const RecParam* frm = param_of(o, "form");
        const RecParam* res = param_of(o, "res");
        if (frm && frm->sval == "xb") continue;
        assert(pre && pls);
        if (pre->sval == "rmsnorm") {
            const bool is_res = (res && res->ival == 1);
            if (is_res) ++aq_rmsnorm_res;
            else ++aq_rmsnorm;
            if (pls->ival == 3) {
                /* 3-plane attn aq_in must also write normed (b_h) for valres_lerp. */
                assert(o.writes.size() == (is_res ? 3u : 2u));
                assert(b.bufs[o.writes[1] - 1].name == "normed");
                if (is_res) assert(b.bufs[o.writes[2] - 1].name == "residual");
            } else {
                assert(pls->ival == 2); /* stacked gate_up MLP */
                assert(o.writes.size() == (is_res ? 2u : 1u));
            }
        } else if (pre->sval == "sigmoid_mul") {
            ++aq_sigmul;
            assert(pls->ival == 1);
        } else if (pre->sval == "silu_mul") {
            ++aq_silumul;
        }
    }
    assert(aq_rmsnorm == 10 && aq_rmsnorm_res == 10 && aq_sigmul == 5 && aq_silumul == 0);

    /* Ensure wt_v does NOT take an AQ operand (reads valres_in). */
    int v_with_valres = 0;
    for (const auto& o : b.ops) {
        if (o.op == "exl3i_dense" && !o.reads.empty()) {
            if (b.bufs[o.reads[0] - 1].name == "valres_in") {
                assert(o.reads.size() == 1);
                ++v_with_valres;
            }
        }
    }
    assert(v_with_valres == 5);

    /* Run T=1 (xb decode), T=32 (f16 prefill), and T=512 (a8g128 AQ prefill). */
    const auto dec = rad_fake::kit(b, { 1 }, {});
    const auto p32 = rad_fake::kit(b, {}, { 32 });
    const auto p512 = rad_fake::kit(b, {}, { 512 });
    for (const auto* k : { dec.get(), p32.get(), p512.get() }) {
        const auto v = rad_fake::run_passes(b, ricursive_exl3::step, { k });
        CHECK_PASSES(b, v);
    }

    const auto v512 = rad_fake::run_passes(b, ricursive_exl3::step, { p512.get() });
    int issued_aq = 0, issued_clamp = 0;
    for (const auto& is : v512[0]->issues) {
        const auto* o = b.op_of(is.op);
        if (o && o->op == "exl3i_actq") ++issued_aq;
        if (o && o->op == "swiglu_clamped") ++issued_clamp;
    }
    assert(issued_aq == 15 && issued_clamp == 5);
}

void test_tp1_tp2_tp4_sharding() {
    std::printf("[TEST] TP1 / TP2 / TP4 sharding (trunk + DFlash2)...\n");
    FORCE_TOK_EXL3I = 0;
    const int64_t n_layers = 5, E = 512, n_head = 80, n_kv = 8, ff = 1024, vocab = 1024;
    MetaBuild mb;
    mb.build(n_layers, E, n_head, n_kv, ff, vocab);
    add_dflash2_meta(mb, vocab, "1 3");
    mb.set("draft.num_attention_heads", "80")
      .set("draft.num_key_value_heads", "8")
      .set("draft.intermediate_size", "1024");
    reg_exl3_trunk(mb, n_layers, E, n_head * 128, n_kv * 128, ff, vocab, /*a8=*/true, false);

    const RadEncoding mx = rad_enc_affine(RAD_FP4E2M1, RAD_E8M0, 1, rad::arch::RAD_MX_GROUP);
    for (int world : { 1, 2, 4 }) {
        for (int rank = 0; rank < world; ++rank) {
            RadBuilder b{};
            b.encs = { { "dflash.draft_head", rad_enc_plain(RAD_BF16) }, { "dflash.", mx } };
            RadBuildCtx ctx = make_ctx(rank, world, 128, 15);
            assert(ricursive_exl3::declare(&b, mb.refresh(), &ctx) == RAD_OK);

            int n_ar = 0;
            for (const auto& o : b.ops)
                if (o.op == "all_reduce" && o.resolved) ++n_ar;
            /* world>1 declared ops: 1 embed_ar + 2*5 trunk per-layer AR + 1 dflash embed_ar + 1 shared dflash AR = 13. */
            if (world == 1) assert(n_ar == 0);
            else            assert(n_ar == 13);

            /* exl3i_rerank must be wired for TP1, TP2, and TP4 when dflash.rerank_head is absent. */
            assert(count_op(b, EXL3I_OP_RERANK) == 1);
            assert(count_op(b, "logit_rerank") == 0);
            const RecOp* rr = nullptr;
            for (const auto& o : b.ops)
                if (o.op == EXL3I_OP_RERANK && o.resolved) rr = &o;
            assert(rr != nullptr);
            assert(param_of(*rr, "N") && param_of(*rr, "N")->ival == vocab / world);
            assert(param_of(*rr, "K") && param_of(*rr, "K")->ival == E);
            assert(param_of(*rr, "R") && param_of(*rr, "R")->ival == 32);
            const RecParam* voff = param_of(*rr, "vocab_off");
            if (world == 1) assert(voff == nullptr);
            else            assert(voff != nullptr && voff->ival == (int64_t)rank * (vocab / world));
            assert(rr->w.size() == 3);
            assert(b.weights[rr->w[0] - 1].name == "output.weight.record");
            assert(b.weights[rr->w[1] - 1].name == "output.weight.suh");
            assert(b.weights[rr->w[2] - 1].name == "output.weight.svh");
            assert(rr->reads.size() == 2);
            assert(b.bufs[rr->reads[0] - 1].name == "df_selh");
            assert(b.bufs[rr->reads[1] - 1].name == "df_cand");
            if (world == 1) {
                assert(rr->writes.size() == 2);
                assert(b.bufs[rr->writes[0] - 1].name == "df_cand");
                assert(b.bufs[rr->writes[1] - 1].name == "df_unary");
                assert(count_op(b, "all_gather") == 0 && count_op(b, "row_topk_merge") == 0);
            } else {
                assert(rr->writes.size() == 3);
                assert(b.bufs[rr->writes[0] - 1].name == "df_cand");
                assert(b.bufs[rr->writes[1] - 1].name == "df_unary");
                assert(b.bufs[rr->writes[2] - 1].name == "df_dpair");
                assert(count_op(b, "all_gather") == 1 && count_op(b, "row_topk_merge") == 1);
            }

            bool found_q = false, found_k = false, found_gu = false;
            for (const auto& w : b.weights) {
                if (w.name == "blk.0.attn_q.weight.record") {
                    found_q = true;
                    assert(w.d.shape[0] == (n_head * 128 / world) / 16);
                }
                if (w.name == "blk.0.attn_k.weight.record") {
                    found_k = true;
                    assert(w.d.shape[0] == (n_kv * 128 / world) / 16);
                }
                if (w.name == "blk.0.ffn_gate_up.weight.record") {
                    found_gu = true;
                    assert(w.d.shape[0] == (2 * ff / world) / 16);
                }
            }
            assert(found_q && found_k && found_gu);

            const auto ver = rad_fake::kit(b, std::vector<int>(2, 16), {});
            const auto cx = rad_fake::context_pass(b, *ver);
            const auto qp = rad_fake::query_pass(b, 2, 16, 15);
            const auto v = rad_fake::run_passes(b, ricursive_exl3::step,
                                                { ver.get(), cx.get(), qp.get() }, rank, world);
            CHECK_PASSES(b, v);
            auto count_issued_op = [&](const std::unique_ptr<RadCtx>& r, const char* name) {
                int k = 0;
                for (const auto& is : r->issues) {
                    const auto* o = b.op_of(is.op);
                    if (o && o->op == name) ++k;
                }
                return k;
            };
            if (world == 1) {
                assert(count_issued_op(v[0], "all_reduce") == 0 &&
                       count_issued_op(v[2], "all_reduce") == 0);
                assert(count_issued_op(v[2], EXL3I_OP_RERANK) == 1);
            } else {
                assert(count_issued_op(v[0], "all_reduce") == 11 &&
                       count_issued_op(v[2], "all_reduce") == 11);
                assert(count_issued_op(v[2], EXL3I_OP_RERANK) == 1);
                assert(count_issued_op(v[2], "all_gather") == 1);
                assert(count_issued_op(v[2], "row_topk_merge") == 1);
            }
        }
    }
}

void test_dflash2_ricursive() {
    std::printf("[TEST] DFlash2 Ricursive (escale=1.0, taps defer=false, 4+1 SWA/NoPE, RAD_KV_FULL)...\n");
    FORCE_TOK_EXL3I = 0;
    MetaBuild mb;
    mb.build(5, 256, 20, 2, 512, 512);
    mb.set("embed_scale", "71.55417527999327");
    add_dflash2_meta(mb, 512, "1 3");
    reg_exl3_trunk(mb, 5, 256, 20 * 128, 2 * 128, 512, 512, /*a8=*/true, false);

    {
        RadArchProbe pr{};
        assert(ricursive_exl3::probe(mb.refresh(), &pr) == RAD_OK);
        assert(pr.shape_probe_ok == 1 && pr.chain_pays == RAD_CHAIN_ALWAYS);
        assert(pr.draft_depth == 15 && pr.draft_depth_fixed == 1);

        mb.set("draft.dflash_config.block_size", "1");
        assert(ricursive_exl3::probe(mb.refresh(), &pr) == RAD_E_FORMAT);
        mb.set("draft.dflash_config.block_size", "16");
        mb.refresh();
    }

    const RadEncoding mx = rad_enc_affine(RAD_FP4E2M1, RAD_E8M0, 1, rad::arch::RAD_MX_GROUP);
    const RadEncoding i8r = rad_enc_affine(RAD_I8, RAD_F16, 1, 128);
    RadBuilder b{};
    b.encs = {
        { "dflash.rerank_head", i8r },
        { "dflash.draft_head", rad_enc_plain(RAD_BF16) },
        { "dflash.", mx },
    };
    RadBuildCtx ctx = make_ctx(0, 1, 512, 15);
    assert(ricursive_exl3::declare(&b, mb.refresh(), &ctx) == RAD_OK);

    assert(b.drafter.kind == RAD_DRAFT_BLOCK);
    assert(b.drafter.depth == 15 && b.drafter.block == 16 && b.drafter.window == 0);
    assert(b.drafter.mask_token == 100278 && b.drafter_short == 4);

    /* Dedicated RAD_KV_FULL drafter group bound to layers 5..9. */
    assert(b.kv_groups.size() == 3);
    assert(b.kv_groups[2].name == "kv_draft" && b.kv_groups[2].d.kind == RAD_KV_FULL &&
           b.kv_groups[2].d.window == 0);
    int draft_binds = 0;
    for (const auto& [lay, grp] : b.binds)
        if (grp == 3) { assert(lay >= 5 && lay <= 9); ++draft_binds; }
    assert(draft_binds == 5);

    /* Verify trunk embed_lookup has mult=71.554..., while drafter embed_lookup has NO mult (escale=1.0). */
    std::vector<const RecOp*> embeds;
    int df_conv_ok = 0, df_attn_swa = 0, df_attn_full = 0, df_rerank = 0;
    for (const auto& o : b.ops) {
        if (o.op == "embed_lookup") embeds.push_back(&o);
        if (o.op == "dflash_conv") {
            const RecParam* taps = param_of(o, "taps");
            const RecParam* grp = param_of(o, "group_size");
            assert(taps && taps->ival == 4 && grp && grp->ival == 16);
            ++df_conv_ok;
        }
        if (o.op == "attn_paged") {
            const RecParam* win = param_of(o, "window");
            const RecParam* csl = param_of(o, "causal");
            if (csl && csl->ival == 0 && win) {
                if (win->ival == 4096) ++df_attn_swa;
                else if (win->ival == 0) ++df_attn_full;
            }
        }
        if (o.op == "logit_rerank") ++df_rerank;
    }
    assert(embeds.size() == 2);
    assert(param_of(*embeds[0], "mult") != nullptr &&
           std::fabs(param_of(*embeds[0], "mult")->dval - 71.55417527999327) < 1e-6);
    assert(param_of(*embeds[1], "mult") == nullptr);
    assert(df_conv_ok == 20); /* 5 layers * 2 convs * (full + short) */
    assert(df_attn_swa == 1 && df_attn_full == 1 && df_rerank == 1);

    /* Verify trunk verify + context + query + short-block query passes. */
    const auto ver = rad_fake::kit(b, std::vector<int>(2, 16), {});
    const auto cx = rad_fake::context_pass(b, *ver);
    const auto qp = rad_fake::query_pass(b, 2, 16, 15);
    const auto qp_lo = rad_fake::query_pass(b, 2, 4, 3);
    const auto v = rad_fake::run_passes(b, ricursive_exl3::step,
                                        { ver.get(), cx.get(), qp.get(), qp_lo.get() });
    CHECK_PASSES(b, v);

    /* On verify pass: tapped layers (1, 3) issue add before cast tap; context issues 4 crope; query issues 8 rope. */
    int cast_taps = 0;
    for (size_t i = 0; i < v[0]->issues.size(); ++i) {
        const auto* o = b.op_of(v[0]->issues[i].op);
        if (o && o->op == "cast" && !o->writes.empty() &&
            b.bufs[o->writes[0] - 1].name == "dflash_src") {
            ++cast_taps;
            assert(i > 0);
            const auto* prev = b.op_of(v[0]->issues[i - 1].op);
            assert(prev && prev->op == "add");
        }
    }
    assert(cast_taps == 2);

    int cx_rope = 0, q_rope = 0;
    for (const auto& is : v[1]->issues) {
        const auto* o = b.op_of(is.op);
        if (o && o->op == "rope") ++cx_rope;
    }
    for (const auto& is : v[2]->issues) {
        const auto* o = b.op_of(is.op);
        if (o && o->op == "rope") ++q_rope;
    }
    assert(cx_rope == 4 && q_rope == 8); /* layers 0..3 only, layer 4 is NoPE */

    /* Also verify exl3i_rerank fallback when dflash.rerank_head is absent at TP1, and run passes. */
    {
        RadBuilder brr{};
        brr.encs = { { "dflash.draft_head", rad_enc_plain(RAD_BF16) }, { "dflash.", mx } };
        assert(ricursive_exl3::declare(&brr, mb.refresh(), &ctx) == RAD_OK);
        assert(count_op(brr, EXL3I_OP_RERANK) == 1);
        const auto ver_rr = rad_fake::kit(brr, std::vector<int>(2, 16), {});
        const auto cx_rr = rad_fake::context_pass(brr, *ver_rr);
        const auto qp_rr = rad_fake::query_pass(brr, 2, 16, 15);
        const auto v_rr = rad_fake::run_passes(brr, ricursive_exl3::step,
                                               { ver_rr.get(), cx_rr.get(), qp_rr.get() });
        CHECK_PASSES(brr, v_rr);
    }

    /* Verify exl3i_rerank TP2/TP4 precedence, R16 replicated guard, rerank_off, and refuse fallback. */
    {
        const int64_t n_layers = 5, E = 512, n_head = 80, n_kv = 8, ff = 1024, vocab = 1024;
        MetaBuild mrr;
        mrr.build(n_layers, E, n_head, n_kv, ff, vocab);
        add_dflash2_meta(mrr, vocab, "1 3");
        mrr.set("draft.num_attention_heads", "80")
           .set("draft.num_key_value_heads", "8")
           .set("draft.intermediate_size", "1024");
        reg_exl3_trunk(mrr, n_layers, E, n_head * 128, n_kv * 128, ff, vocab, /*a8=*/true,
                       /*r16_head=*/false);

        /* 1. dflash.rerank_head takes precedence over EXL3I_OP_RERANK at TP2 and TP4. */
        for (int world : { 2, 4 }) {
            RadBuilder b{};
            b.encs = {
                { "dflash.rerank_head", i8r },
                { "dflash.draft_head", rad_enc_plain(RAD_BF16) },
                { "dflash.", mx },
            };
            RadBuildCtx c = make_ctx(world - 1, world, 128, 15);
            assert(ricursive_exl3::declare(&b, mrr.refresh(), &c) == RAD_OK);
            assert(count_op(b, "logit_rerank") == 1);
            assert(count_op(b, EXL3I_OP_RERANK) == 0);
            const auto ver_p = rad_fake::kit(b, std::vector<int>(2, 16), {});
            const auto cx_p = rad_fake::context_pass(b, *ver_p);
            const auto qp_p = rad_fake::query_pass(b, 2, 16, 15);
            const auto vp = rad_fake::run_passes(b, ricursive_exl3::step,
                                                 { ver_p.get(), cx_p.get(), qp_p.get() },
                                                 world - 1, world);
            CHECK_PASSES(b, vp);
        }

        /* 2. rerank_off test pin disables EXL3I_OP_RERANK at TP2. */
        {
            rad::exl3::exl3_test_pins().rerank_off = true;
            RadBuilder b{};
            b.encs = { { "dflash.draft_head", rad_enc_plain(RAD_BF16) }, { "dflash.", mx } };
            RadBuildCtx c = make_ctx(1, 2, 128, 15);
            const int rc = ricursive_exl3::declare(&b, mrr.refresh(), &c);
            rad::exl3::exl3_test_pins().rerank_off = false;
            assert(rc == RAD_OK);
            assert(count_op(b, EXL3I_OP_RERANK) == 0);
            const auto ver_p = rad_fake::kit(b, std::vector<int>(2, 16), {});
            const auto cx_p = rad_fake::context_pass(b, *ver_p);
            const auto qp_p = rad_fake::query_pass(b, 2, 16, 15);
            const auto vp = rad_fake::run_passes(b, ricursive_exl3::step,
                                                 { ver_p.get(), cx_p.get(), qp_p.get() }, 1, 2);
            CHECK_PASSES(b, vp);
        }

        /* 3. Refusing EXL3I_OP_RERANK falls back cleanly at TP4. */
        {
            RadBuilder b{};
            b.encs = { { "dflash.draft_head", rad_enc_plain(RAD_BF16) }, { "dflash.", mx } };
            b.refuse.insert(EXL3I_OP_RERANK);
            RadBuildCtx c = make_ctx(3, 4, 128, 15);
            assert(ricursive_exl3::declare(&b, mrr.refresh(), &c) == RAD_OK);
            assert(count_op(b, EXL3I_OP_RERANK) == 0);
            const auto ver_p = rad_fake::kit(b, std::vector<int>(2, 16), {});
            const auto cx_p = rad_fake::context_pass(b, *ver_p);
            const auto qp_p = rad_fake::query_pass(b, 2, 16, 15);
            const auto vp = rad_fake::run_passes(b, ricursive_exl3::step,
                                                 { ver_p.get(), cx_p.get(), qp_p.get() }, 3, 4);
            CHECK_PASSES(b, vp);
        }

        /* 4. Replicated R16 output.weight skips EXL3I_OP_RERANK at TP2/TP4. */
        {
            reg_exl3_trunk(mrr, n_layers, E, n_head * 128, n_kv * 128, ff, vocab, /*a8=*/true,
                           /*r16_head=*/true);
            RadBuilder b{};
            b.encs = { { "dflash.draft_head", rad_enc_plain(RAD_BF16) }, { "dflash.", mx } };
            RadBuildCtx c = make_ctx(1, 2, 128, 15);
            assert(ricursive_exl3::declare(&b, mrr.refresh(), &c) == RAD_OK);
            assert(count_op(b, EXL3I_OP_RERANK) == 0);
            const auto ver_p = rad_fake::kit(b, std::vector<int>(2, 16), {});
            const auto cx_p = rad_fake::context_pass(b, *ver_p);
            const auto qp_p = rad_fake::query_pass(b, 2, 16, 15);
            const auto vp = rad_fake::run_passes(b, ricursive_exl3::step,
                                                 { ver_p.get(), cx_p.get(), qp_p.get() }, 1, 2);
            CHECK_PASSES(b, vp);
        }
    }
}

void test_dflash2_metadata_refusals() {
    std::printf("[TEST] DFlash2 metadata refusals (conv, power-of-two block_size, strict IDs)...\n");
    V3_MAP.clear();
    FORCE_TOK_EXL3I = 0;

    const RadEncoding mx = rad_enc_affine(RAD_FP4E2M1, RAD_E8M0, 1, rad::arch::RAD_MX_GROUP);
    auto make_base = [&](MetaBuild& mb, int64_t n_layers = 5) {
        mb.build(n_layers, 256, 20, 2, 512, 512);
        add_dflash2_meta(mb, 512, "1 3");
        reg_exl3_trunk(mb, n_layers, 256, 20 * 128, 2 * 128, 512, 512, /*a8=*/true, false);
    };
    auto decl_with = [&](MetaBuild& mb, int max_spec = 15) {
        RadBuilder b{};
        b.encs = { { "dflash.draft_head", rad_enc_plain(RAD_BF16) }, { "dflash.", mx } };
        RadBuildCtx ctx = make_ctx(0, 1, 512, max_spec);
        return ricursive_exl3::declare(&b, mb.refresh(), &ctx);
    };

    /* Baseline passes, and max_spec override with power-of-two trained block_size passes. */
    {
        MetaBuild mb;
        make_base(mb);
        assert(decl_with(mb, 15) == RAD_OK);
        assert(decl_with(mb, 7) == RAD_OK);

        mb.set("draft.dflash_config.block_size", "null");
        RadArchProbe pr{};
        assert(ricursive_exl3::probe(mb.refresh(), &pr) == RAD_OK);
        assert(pr.draft_depth == 15);
        assert(decl_with(mb, 15) == RAD_OK);
    }

    /* conv_kernel_size != 4 refused (never silently falls back to libref / taps=2). */
    for (const char* bad_cks : { "2", "0", "-1", "bad" }) {
        MetaBuild mb;
        make_base(mb);
        mb.set("draft.dflash_config.conv_kernel_size", bad_cks);
        const int rc = decl_with(mb);
        assert(rc != RAD_OK);
    }

    /* conv_group_size == 0, != 16, or non-numeric refused (never creates NG=0 buffers). */
    for (const char* bad_cgs : { "0", "8", "-16", "bad" }) {
        MetaBuild mb;
        make_base(mb);
        mb.set("draft.dflash_config.conv_group_size", bad_cgs);
        const int rc = decl_with(mb);
        assert(rc != RAD_OK);
    }

    /* Non-power-of-two / invalid block_size refused in BOTH probe() and declare() even with max_spec=15. */
    for (const char* bad_bs : { "3", "1", "0", "-4", "bad" }) {
        MetaBuild mb;
        make_base(mb);
        mb.set("draft.dflash_config.block_size", bad_bs);
        RadArchProbe pr{};
        assert(ricursive_exl3::probe(mb.refresh(), &pr) == RAD_E_FORMAT);
        assert(decl_with(mb, 15) == RAD_E_FORMAT);
    }

    /* Strict target_layer_ids: out-of-range, non-numeric, negative, float, duplicate, overflow, empty. */
    for (const char* bad_tids : { "1 99", "1 bad", "-1", "1.5", "1 1", "   " }) {
        MetaBuild mb;
        make_base(mb);
        mb.set("draft.dflash_config.target_layer_ids", bad_tids);
        assert(decl_with(mb) == RAD_E_INVAL);
    }
    {
        MetaBuild mb;
        make_base(mb, /*n_layers=*/10);
        mb.set("draft.dflash_config.target_layer_ids", "0 1 2 3 4 5 6 7 8");
        assert(decl_with(mb) == RAD_E_INVAL);
    }

    /* Strict no_rope_layers: out-of-range, non-numeric, negative, float, duplicate, whitespace; empty optional ok. */
    for (const char* bad_nrl : { "4 99", "bad", "-1", "1.5", "0 0", "   " }) {
        MetaBuild mb;
        make_base(mb);
        mb.set("draft.no_rope_layers", bad_nrl);
        assert(decl_with(mb) == RAD_E_INVAL);
    }
    {
        MetaBuild mb;
        make_base(mb);
        mb.set("draft.no_rope_layers", "");
        assert(decl_with(mb) == RAD_OK);
    }
}

void test_refusals_and_variants() {
    std::printf("[TEST] Refusals and variant configurations...\n");
    V3_MAP.clear();
    FORCE_TOK_EXL3I = 0;

    {
        MetaBuild mb;
        mb.build();
        mb.set("gate_full_precision", "0");
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(0, 1, 128);
        assert(ricursive_exl3::declare(&b, mb.refresh(), &ctx) == RAD_E_INVAL);
    }
    {
        MetaBuild mb;
        mb.build();
        mb.set("hidden_act", "gelu");
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(0, 1, 128);
        assert(ricursive_exl3::declare(&b, mb.refresh(), &ctx) == RAD_E_INVAL);
    }
    {
        MetaBuild mb;
        mb.build();
        mb.set("attention_bias", "1");
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(0, 1, 128);
        assert(ricursive_exl3::declare(&b, mb.refresh(), &ctx) == RAD_E_INVAL);
    }
    {
        MetaBuild mb;
        mb.build();
        mb.set("mlp_bias", "1");
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(0, 1, 128);
        assert(ricursive_exl3::declare(&b, mb.refresh(), &ctx) == RAD_E_INVAL);
    }
    {
        MetaBuild mb;
        mb.build();
        mb.set("tie_word_embeddings", "1");
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(0, 1, 128);
        assert(ricursive_exl3::declare(&b, mb.refresh(), &ctx) == RAD_E_UNSUPPORTED);
    }
    {
        MetaBuild mb;
        RadModelMeta* m = mb.build(5, 192, 20, 2, 512, 512);
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(0, 1, 128);
        assert(ricursive_exl3::declare(&b, m, &ctx) == RAD_E_SHAPE);
    }
    {
        MetaBuild mb;
        RadModelMeta* m = mb.build();
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(0, 3, 128);
        assert(ricursive_exl3::declare(&b, m, &ctx) == RAD_E_UNSUPPORTED);
    }
    {
        FORCE_TOK_EXL3I = 1;
        MetaBuild mb;
        RadModelMeta* m = mb.build();
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(0, 1, 128);
        assert(ricursive_exl3::declare(&b, m, &ctx) == RAD_E_DTYPE);
        FORCE_TOK_EXL3I = 0;
    }

    /* Variant: use_valres=0, ffn_clamp_threshold=0, omitted embed_scale -> 4-plane aq_in + silu_mul. */
    {
        MetaBuild mb;
        mb.build(5, 256, 20, 2, 512, 512);
        mb.set("use_valres", "0").set("ffn_clamp_threshold", "0").set("embed_scale", "null");
        reg_exl3_trunk(mb, 5, 256, 20 * 128, 2 * 128, 512, 512, /*a8=*/true, false);

        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(0, 1, 512);
        assert(ricursive_exl3::declare(&b, mb.refresh(), &ctx) == RAD_OK);
        assert(count_op(b, "valres_lerp") == 0);
        assert(count_op(b, "swiglu_clamped") == 0);
        assert(count_op(b, "silu_mul") == 5);

        int aq4 = 0, aq4_res = 0, aq_silu = 0;
        for (const auto& o : b.ops) {
            if (o.op == "embed_lookup") assert(param_of(o, "mult") == nullptr);
            if (o.op == "exl3i_actq" && o.resolved) {
                const RecParam* frm = param_of(o, "form");
                if (frm && frm->sval == "xb") continue;
                const RecParam* res = param_of(o, "res");
                const RecParam* pre = param_of(o, "pre");
                const RecParam* pls = param_of(o, "planes");
                if (pre && pre->sval == "rmsnorm" && pls && pls->ival == 4) {
                    if (res && res->ival == 1) ++aq4_res;
                    else ++aq4;
                }
                if (pre && pre->sval == "silu_mul" && pls && pls->ival == 1) ++aq_silu;
            }
        }
        assert(aq4 == 5 && aq4_res == 5 && aq_silu == 5);
        const auto p512 = rad_fake::kit(b, {}, { 512 });
        const auto v = rad_fake::run_passes(b, ricursive_exl3::step, { p512.get() });
        CHECK_PASSES(b, v);
    }
}

void test_multi_instance_isolation() {
    std::printf("[TEST] Multi-instance slot isolation and shape_probe...\n");
    V3_MAP.clear();
    FORCE_TOK_EXL3I = 0;
    MetaBuild mb0, mb1;
    RadModelMeta* m0 = mb0.build(5, 256, 20, 2, 512, 512);
    mb1.build(5, 512, 20, 2, 1024, 512);
    mb1.set("embed_scale", "22.627416997969522");
    RadModelMeta* m1 = mb1.refresh();

    RadBuilder b0{}, b1{}, bp{};
    RadBuildCtx c0 = make_ctx(0, 1, 128);
    RadBuildCtx c1 = make_ctx(0, 1, 128);
    c1.slot_base = 1;
    RadBuildCtx cp = make_ctx(0, 1, 128);
    cp.shape_probe = 1;
    cp.scope = "probe";

    assert(ricursive_exl3::declare(&b0, m0, &c0) == RAD_OK);
    assert(ricursive_exl3::declare(&b1, m1, &c1) == RAD_OK);
    assert(ricursive_exl3::declare(&bp, m1, &cp) == RAD_OK);
    assert(ricursive_exl3::g_models[0]->g.n_embd == 256);
    assert(ricursive_exl3::g_models[1]->g.n_embd == 512);
    assert(ricursive_exl3::g_probe_model == nullptr);

    auto dc0 = rad_fake::kit(b0, { 1 }, {});
    auto dc1 = rad_fake::kit(b1, { 1 }, {});
    RadCtx r0{};
    r0.b = &b0; r0.rank = 0; r0.world = 1; r0.slot_base = 0; r0.batch = &dc0->b;
    RadCtx r1{};
    r1.b = &b1; r1.rank = 0; r1.world = 1; r1.slot_base = 1; r1.batch = &dc1->b;
    ricursive_exl3::step(&r0, &dc0->b);
    ricursive_exl3::step(&r1, &dc1->b);
    assert(r0.step_fail.empty() && r1.step_fail.empty());
    assert(report_lint(lint_step(b0, { &r0 })) == 0);
    assert(report_lint(lint_step(b1, { &r1 })) == 0);

    bool has_scoped_res = false;
    for (const auto& bf : bp.bufs)
        if (bf.name == "probe.residual") has_scoped_res = true;
    assert(has_scoped_res);
}

void test_control_vector() {
    std::printf("[TEST] Control vector (probe.control_vector_ok + HcProject declare/step)...\n");
    V3_MAP.clear();
    FORCE_TOK_EXL3I = 0;
    MetaBuild mb;
    RadModelMeta* m = mb.build(5, 256, 20, 2, 512, 512);

    RadArchProbe pr{};
    assert(ricursive_exl3::probe(m, &pr) == RAD_OK);
    assert(pr.control_vector_ok == 1);

    const int64_t n_layers = 5;
    const int64_t n_embd = 256;
    std::vector<float> dirs((size_t)(n_layers * n_embd), 0.125f);
    std::vector<float> scales((size_t)n_layers, 0.0f);
    scales[1] = 1.0f;
    scales[3] = -0.5f;

    RadControlVector cv{};
    cv.dir = dirs.data();
    cv.scales = scales.data();
    cv.n_layers = n_layers;
    cv.n_embd = n_embd;

    RadBuilder b{};
    RadBuildCtx ctx = make_ctx(0, 1, 64);
    ctx.cvec = &cv;
    assert(ricursive_exl3::declare(&b, m, &ctx) == RAD_OK);

    bool has_mask = false;
    int n_hc_proj = 0;
    for (const auto& bf : b.bufs) {
        if (bf.name == "projection_on") has_mask = true;
    }
    for (const auto& op : b.ops) {
        if (op.op == "hc_project") ++n_hc_proj;
    }
    assert(has_mask);
    assert(n_hc_proj == 2);

    auto dc = rad_fake::kit(b, { 1 }, {});
    dc->b.control_vector = 1;
    RadCtx rc{};
    rc.b = &b; rc.rank = 0; rc.world = 1; rc.slot_base = 0; rc.batch = &dc->b;
    ricursive_exl3::step(&rc, &dc->b);
    assert(rc.step_fail.empty());
    assert(report_lint(lint_step(b, { &rc })) == 0);
    int issued_proj = 0;
    for (const auto& call : rc.issues) {
        if (b.ops[(size_t)call.op - 1].op == "hc_project") ++issued_proj;
    }
    assert(issued_proj == 2);

    auto dc2 = rad_fake::kit(b, { 1 }, {});
    dc2->b.control_vector = 0;
    RadCtx rc2{};
    rc2.b = &b; rc2.rank = 0; rc2.world = 1; rc2.slot_base = 0; rc2.batch = &dc2->b;
    ricursive_exl3::step(&rc2, &dc2->b);
    assert(rc2.step_fail.empty());
    assert(report_lint(lint_step(b, { &rc2 })) == 0);
    int issued_proj_off = 0;
    for (const auto& call : rc2.issues) {
        if (b.ops[(size_t)call.op - 1].op == "hc_project") ++issued_proj_off;
    }
    assert(issued_proj_off == 0);
}

}  /* namespace */

int main() {
    test_bf16_declare_and_step();
    test_exl3_v3_aq_and_fuse();
    test_tp1_tp2_tp4_sharding();
    test_dflash2_ricursive();
    test_dflash2_metadata_refusals();
    test_refusals_and_variants();
    test_multi_instance_isolation();
    test_control_vector();
    assert(radtest::failures().load() == 0);
    std::printf("ricursive_exl3_test: all checks passed\n");
    return 0;
}
