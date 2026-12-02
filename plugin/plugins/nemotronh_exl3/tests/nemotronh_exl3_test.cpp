/* nemotronh_exl3_test.cpp -- host unit test for nemotronh_exl3 (Nemotron-H 74B-A9B EXL3-V3). */
#define RAD_ARCH_NO_EXPORTS 1
#undef NDEBUG

#include "arch_fakes.h"
#include "exl3i_encoding.h"

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

struct V3Weight {
    int m = 64, cb = EXL3I_CB_MAD, stacked = 0;
    int64_t rows = 0, cols = 0;
    int r16 = 0;
};

static std::unordered_map<std::string, V3Weight> V3_MAP;
static std::vector<std::pair<int64_t, int64_t>> LAYER_EF;
static int EXPERTS_PLAIN = 0;
static int HAS_RADIO_WEIGHTS = 0;
static int FORCE_SSM_DT_EXL3I = 0;
static int FORCE_TOK_EXL3I = 0;

static int parse_blk_layer(const char* source) {
    if (!source || std::strncmp(source, "blk.", 4) != 0) return -1;
    char* end = nullptr;
    const long l = std::strtol(source + 4, &end, 10);
    if (end == source + 4 || *end != '.') return -1;
    return (int)l;
}

static int test_weight_encoding(RadBuilder* b, const char* source, RadEncoding* out,
                                int64_t* shape, uint32_t* rank) {
    if (source) {
        auto it = V3_MAP.find(source);
        if (it != V3_MAP.end()) {
            const V3Weight& w = it->second;
            if (shape) {
                shape[0] = w.rows;
                shape[1] = w.cols;
            }
            if (rank) *rank = 2;
            return w.r16 ? exl3i_encoding_make_r16(w.m, w.cb, w.stacked, w.rows, w.cols, out)
                         : exl3i_encoding_make(w.m, w.cb, w.stacked, w.rows, w.cols, out);
        }
        if (std::strstr(source, "v.patch.weight")) {
            if (!HAS_RADIO_WEIGHTS) return RAD_E_NOTFOUND;
            *out = rad_enc_plain(RAD_BF16);
            if (shape) { shape[0] = 1280; shape[1] = 2304; }
            if (rank) *rank = 2;
            return RAD_OK;
        }
        if (FORCE_TOK_EXL3I && !std::strcmp(source, "token_embd.weight")) {
            exl3i_encoding_make(64, EXL3I_CB_MAD, 0, 131072, 2688, out);
            if (shape) { shape[0] = 131072; shape[1] = 2688; }
            if (rank) *rank = 2;
            return RAD_OK;
        }
        if (FORCE_SSM_DT_EXL3I && std::strstr(source, ".ssm_dt.weight")) {
            exl3i_encoding_make(64, EXL3I_CB_MAD, 0, 128, 2688, out);
            if (shape) { shape[0] = 128; shape[1] = 2688; }
            if (rank) *rank = 2;
            return RAD_OK;
        }
        if (std::strstr(source, ".ffn_up_exps.")) {
            const int l = parse_blk_layer(source);
            const int64_t F = (l >= 0 && l < (int)LAYER_EF.size() && LAYER_EF[(size_t)l].second > 0)
                                  ? LAYER_EF[(size_t)l].second
                                  : 2048;
            if (EXPERTS_PLAIN) *out = rad_enc_plain(RAD_BF16);
            else exl3i_encoding_make(48, EXL3I_CB_MAD, 0, F, 1024, out);
            if (shape) { shape[0] = F; shape[1] = 1024; }
            if (rank) *rank = 2;
            return RAD_OK;
        }
        if (std::strstr(source, ".ffn_down_exps.")) {
            const int l = parse_blk_layer(source);
            const int64_t F = (l >= 0 && l < (int)LAYER_EF.size() && LAYER_EF[(size_t)l].second > 0)
                                  ? LAYER_EF[(size_t)l].second
                                  : 2048;
            if (EXPERTS_PLAIN) *out = rad_enc_plain(RAD_BF16);
            else exl3i_encoding_make(64, EXL3I_CB_MAD, 0, 1024, F, out);
            if (shape) { shape[0] = 1024; shape[1] = F; }
            if (rank) *rank = 2;
            return RAD_OK;
        }
        if (std::strstr(source, ".ssm_dt.weight") || !std::strcmp(source, "token_embd.weight")) {
            *out = rad_enc_plain(RAD_BF16);
            return RAD_OK;
        }
    }
    return rad_weight_encoding(b, source, out, shape, rank);
}

#define rad_weight_encoding test_weight_encoding
#include "../nemotronh_exl3.cpp"
#undef rad_weight_encoding

namespace {

enum HeadMode { kHeadBf16, kHeadExl3Natural, kHeadExl3R16 };
enum SharedMode { kSharedBf16, kSharedExl3, kSharedMixedF16 };

static const std::pair<int64_t, int64_t> kPuzzle12[12] = {
    { 240, 1536 }, { 240, 2048 },
    { 304, 1536 }, { 304, 2048 }, { 304, 2304 },
    { 368, 2048 }, { 368, 2304 }, { 368, 2560 },
    { 432, 2304 }, { 432, 2560 },
    { 496, 2304 }, { 496, 2560 }
};

struct MetaBuild {
    std::vector<std::string> keys, vals;
    std::vector<const char*> kp, vp;
    RadModelMeta m{};
    std::vector<std::string> kinds;

    void kv(const std::string& k, const std::string& v) {
        keys.push_back(k);
        vals.push_back(v);
    }

    RadModelMeta* finish(bool lili = true, bool radio = false, bool aq_all = true) {
        m = RadModelMeta{};
        m.arch_id = "nemotronh";
        m.name = "Nemotron-3.5-Bolt-74B-A9B-EXL3";
        m.quant = "exl3";
        m.n_layers = 88;
        m.n_embd = 2688;
        m.n_head = 32;
        m.n_head_kv = 2;
        m.head_dim = 128;
        m.n_ff = 5376;
        m.n_vocab = 131072;
        m.n_ctx_train = 262144;
        m.n_expert = 496;
        m.n_expert_used = 9;
        m.n_expert_shared = 1;
        m.rms_eps = 1e-5f;
        m.rope_theta = 10000.0f;
        m.rope_scale = 1.0f;

        /* 88 layers: 40 mamba, 40 moe, 8 attention. */
        kinds.clear();
        std::string lbt;
        int nm = 0, ne = 0, na = 0;
        for (int l = 0; l < 88; ++l) {
            std::string k;
            if (na < 8 && (l % 11 == 5)) { k = "attention"; ++na; }
            else if (nm <= ne && nm < 40) { k = "mamba"; ++nm; }
            else if (ne < 40) { k = "moe"; ++ne; }
            else { k = "mamba"; ++nm; }
            kinds.push_back(k);
            if (l) lbt += " ";
            lbt += k;
        }
        assert(nm == 40 && ne == 40 && na == 8);

        kv("layers_block_type", lbt);
        kv("mamba_num_heads", "128");
        kv("mamba_head_dim", "64");
        kv("ssm_state_size", "128");
        kv("n_groups", "8");
        kv("conv_kernel", "4");
        kv("use_conv_bias", "1");
        kv("mamba_proj_bias", "0");
        kv("use_bias", "0");
        kv("mamba_hidden_act", "silu");
        kv("mlp_hidden_act", "relu2");
        kv("moe_latent_size", "1024");
        kv("moe_shared_expert_intermediate_size", "5376");
        kv("n_shared_experts", "1");
        kv("scoring_func", "sigmoid");
        kv("n_group", "1");
        kv("topk_group", "1");
        kv("routed_scaling_factor", "5.0");
        kv("norm_topk_prob", "1");
        kv("attention_bias", "0");
        kv("mlp_bias", "0");
        kv("num_nextn_predict_layers", "0");
        kv("residual_in_fp32", "0");
        kv("tie_word_embeddings", "0");

        int moe_idx = 0;
        for (int l = 0; l < 88; ++l) {
            if (kinds[(size_t)l] != "moe") continue;
            const auto& ef = kPuzzle12[moe_idx % 12];
            ++moe_idx;
            const std::string p = "block_configs." + std::to_string(l) + ".";
            kv(p + "n_routed_experts", std::to_string(ef.first));
            kv(p + "moe_intermediate_size", std::to_string(ef.second));
            kv(p + "num_experts_per_tok", "9");
        }

        if (lili) {
            kv("draft.architectures", "[\"LiLiCorr\"]");
            kv("draft.num_hidden_layers", "4");
            kv("draft.head_dim", "128");
            kv("draft.num_attention_heads", "32");
            kv("draft.num_key_value_heads", "2");
            kv("draft.intermediate_size", "5120");
            kv("draft.rms_norm_eps", "1e-5");
            kv("draft.rope_theta", "10000.0");
            kv("draft.dflash_config.block_size", "8");
            kv("draft.dflash_config.conv_kernel_size", "2");
            kv("draft.dflash_config.conv_group_size", "16");
            kv("draft.dflash_config.target_layer_ids", "5 19 33 47 61");
            kv("draft.dflash_config.lilicorr_enabled", "1");
            kv("draft.dflash_config.attention_sink_bias", "1");
            kv("draft.dflash_config.lilicorr_candidate_topk", "8");
            kv("draft.dflash_config.lilicorr_hidden_size", "1024");
            kv("draft.dflash_config.lilicorr_num_heads", "8");
            kv("draft.dflash_config.lilicorr_num_layers", "2");
            kv("draft.dflash_config.lilicorr_mlp_ratio", "2.0");
            kv("draft.dflash_config.lilicorr_factor_dim", "1024");
            kv("draft.dflash_config.mask_token_id", "2");
        }

        if (radio) {
            kv("vision_config.model_type", "radio");
            kv("vision_config.num_hidden_layers", "4");
            kv("vision_config.hidden_size", "1280");
            kv("vision_config.num_attention_heads", "16");
            kv("vision_config.mlp_ratio", "4.0");
            kv("vision_config.patch_size", "16");
            kv("vision_config.layer_norm_eps", "1e-6");
            kv("vision_config.max_img_size", "2048");
            kv("vision_config.num_cls_tokens", "1");
            kv("vision_config.num_registers", "4");
            kv("vision_config.video_temporal_patch_size", "2");
            kv("vision_config.num_channels", "3");
            kv("downsample_ratio", "0.5");
            kv("projector_hidden_size", "4096");
        }

        if (aq_all) {
            for (const auto& it : V3_MAP) {
                if (it.first == "output.weight") continue;
                kv("exl3.act." + it.first, "a8g128");
            }
        }

        kp.clear();
        vp.clear();
        for (size_t i = 0; i < keys.size(); ++i) {
            kp.push_back(keys[i].c_str());
            vp.push_back(vals[i].c_str());
        }
        m.n_kv = (int)keys.size();
        m.kv_key = kp.data();
        m.kv_val = vp.data();
        return &m;
    }
};

void reg_bolt_exl3i(const MetaBuild& mb, HeadMode head_mode, SharedMode sh_mode) {
    V3_MAP.clear();
    LAYER_EF.assign(88, { 0, 0 });
    const int64_t E = 2688, Wa = 8192, GNa = 1024, L = 1024, Sh = 5376, V = 131072;
    auto add = [&](const char* fmt, int l, int64_t rows, int64_t cols, int m = 64) {
        char nm[96];
        std::snprintf(nm, sizeof nm, fmt, l);
        V3_MAP[nm] = { m, EXL3I_CB_MAD, 0, rows, cols, 0 };
    };
    int moe_idx = 0;
    for (int l = 0; l < 88; ++l) {
        const std::string& k = mb.kinds[(size_t)l];
        if (k == "mamba") {
            add("blk.%d.ssm_in_z.weight", l, Wa, E);
            add("blk.%d.ssm_in_xbc.weight", l, Wa + 2 * GNa, E);
            add("blk.%d.ssm_out.weight", l, E, Wa);
        } else if (k == "attention") {
            add("blk.%d.attn_q.weight", l, 4096, E);
            add("blk.%d.attn_k.weight", l, 256, E);
            add("blk.%d.attn_v.weight", l, 256, E);
            add("blk.%d.attn_output.weight", l, E, 4096);
        } else {
            LAYER_EF[(size_t)l] = kPuzzle12[moe_idx % 12];
            ++moe_idx;
            add("blk.%d.ffn_latent_in.weight", l, L, E);
            add("blk.%d.ffn_latent_out.weight", l, E, L);
            if (sh_mode != kSharedBf16) {
                add("blk.%d.ffn_up_shexp.weight", l, Sh, E);
                add("blk.%d.ffn_down_shexp.weight", l, E, Sh);
            }
        }
    }
    if (head_mode == kHeadExl3Natural) {
        V3_MAP["output.weight"] = { 96, EXL3I_CB_MAD, 0, V, E, 0 };
    } else if (head_mode == kHeadExl3R16) {
        V3_MAP["output.weight"] = { 96, EXL3I_CB_MAD, 0, V, E, 1 };
    }
}

RadBuildCtx make_ctx(int rank = 0, int world = 1, int64_t max_tok = 512, int max_spec = 0,
                     int64_t enc_patches = 0) {
    RadBuildCtx c{};
    c.rank = rank;
    c.world_size = world;
    c.max_tok = max_tok;
    c.max_seqs = 4;
    c.max_ctx = 8192;
    c.max_spec = max_spec;
    c.max_enc_patches = enc_patches;
    return c;
}

void test_probe_and_puzzle_88_tp() {
    std::printf("[TEST] probe + 88-layer Puzzle (12 E/F classes) across TP1/2/4...\n");
    MetaBuild mb_seed;
    mb_seed.finish(true, true, false);
    reg_bolt_exl3i(mb_seed, kHeadExl3R16, kSharedExl3);

    MetaBuild mb;
    RadModelMeta* m = mb.finish(true, true, true);

    RadArchProbe p{};
    assert(nemotronh_exl3::probe(m, &p) == RAD_OK);
    assert(p.shape_probe_ok == 1);
    assert(p.draft_depth == 7);
    assert(p.draft_depth_fixed == 1);
    assert(p.enc_merge == 4);

    for (int world : { 1, 2, 4 }) {
        const std::vector<int> ranks = world > 1 ? std::vector<int>{ 0, world - 1 }
                                                 : std::vector<int>{ 0 };
        for (int rank : ranks) {
            RadBuilder b{};
            RadBuildCtx ctx = make_ctx(rank, world, 512, 0, 0);
            assert(nemotronh_exl3::declare(&b, m, &ctx) == RAD_OK);
            assert(nemotronh_exl3::g_models[0]->classes.size() == 12);

            for (const auto& kv : nemotronh_exl3::g_models[0]->classes) {
                const rad_buf ecnt = kv.second.ecnt;
                assert(ecnt > 0);
                assert(b.bufs[ecnt - 1].d.kind == RAD_BUF_PERSIST);
            }

            int moe_up_cnt = 0, moe_dn_cnt = 0;
            int aq_mamba = 0, aq_attn = 0, aq_moe2 = 0, aq_res1 = 0;
            for (const auto& op : b.ops) {
                if (op.op == EXL3I_OP_MOE_GU) assert(false);
                if (op.op == EXL3I_OP_MOE_UP) {
                    ++moe_up_cnt;
                    bool got_relu2 = false, got_hrot = false;
                    for (const auto& pr : op.p) {
                        if (pr.key == "act" && pr.sval == "relu2") got_relu2 = true;
                        if (pr.key == "h_rot" && pr.ival == 1) got_hrot = true;
                    }
                    assert(got_relu2 && got_hrot);
                } else if (op.op == EXL3I_OP_MOE_DN) {
                    ++moe_dn_cnt;
                } else if (op.op == EXL3I_OP_ACTQ) {
                    std::string pre, form;
                    long long planes = 0, res = 0;
                    for (const auto& pr : op.p) {
                        if (pr.key == "pre") pre = pr.sval;
                        if (pr.key == "form") form = pr.sval;
                        if (pr.key == "planes") planes = pr.ival;
                        if (pr.key == "res") res = pr.ival;
                    }
                    if (form == "xb") continue;
                    if (res == 1) {
                        ++aq_res1;
                    } else if (pre == "rmsnorm") {
                        if (planes == 3) ++aq_attn;
                        else if (planes == 2) {
                            /* 40 Mamba (h_buf != 0) + 40 LatentMoE (2 planes when sh_up EXL3). */
                            ++aq_mamba;
                        }
                    }
                }
            }
            (void)aq_moe2;
            assert(moe_up_cnt == 40 && moe_dn_cnt == 40);
            assert(aq_attn == 8);
            assert(aq_mamba == 80);
            assert(aq_res1 == 88);

            auto dc = rad_fake::kit(b, { 1 }, {});
            auto pf = rad_fake::kit(b, {}, { 512 }, 512);
            auto mx = rad_fake::kit(b, { 1, 1 }, { 16 }, 32);
            auto v = rad_fake::run_passes(b, nemotronh_exl3::step,
                                          { dc.get(), pf.get(), mx.get() }, rank, world);
            CHECK_PASSES(b, v);
        }
    }
}

void test_refusals() {
    std::printf("[TEST] Refusals (ssm_dt/token_embd exl3i, BF16 experts, TP3, spec>31, bad act)...\n");
    MetaBuild mb_seed;
    mb_seed.finish(false, false, false);
    reg_bolt_exl3i(mb_seed, kHeadExl3R16, kSharedBf16);
    MetaBuild mb;
    RadModelMeta* m = mb.finish(false, false, false);

    /* ssm_dt forced to exl3i -> RAD_E_DTYPE */
    FORCE_SSM_DT_EXL3I = 1;
    {
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(0, 1, 128, 0);
        assert(nemotronh_exl3::declare(&b, m, &ctx) == RAD_E_DTYPE);
    }
    FORCE_SSM_DT_EXL3I = 0;

    /* token_embd forced to exl3i -> RAD_E_DTYPE */
    FORCE_TOK_EXL3I = 1;
    {
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(0, 1, 128, 0);
        assert(nemotronh_exl3::declare(&b, m, &ctx) == RAD_E_DTYPE);
    }
    FORCE_TOK_EXL3I = 0;

    /* Plain BF16 experts -> RAD_E_UNSUPPORTED */
    EXPERTS_PLAIN = 1;
    {
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(0, 1, 128, 0);
        assert(nemotronh_exl3::declare(&b, m, &ctx) == RAD_E_UNSUPPORTED);
    }
    EXPERTS_PLAIN = 0;

    /* TP3 -> RAD_E_UNSUPPORTED */
    {
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(0, 3, 128, 0);
        assert(nemotronh_exl3::declare(&b, m, &ctx) == RAD_E_UNSUPPORTED);
    }

    /* max_spec > 31 -> RAD_E_UNSUPPORTED */
    {
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(0, 1, 128, 32);
        assert(nemotronh_exl3::declare(&b, m, &ctx) == RAD_E_UNSUPPORTED);
    }

    /* Invalid exl3.act -> RAD_E_FORMAT */
    {
        MetaBuild mb_bad;
        mb_bad.kv("exl3.act.blk.0.ssm_in_z.weight", "bogus");
        RadModelMeta* m_bad = mb_bad.finish(false, false, false);
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(0, 1, 128, 0);
        assert(nemotronh_exl3::declare(&b, m_bad, &ctx) == RAD_E_FORMAT);
    }
}

void test_tp4_kv_replication() {
    std::printf("[TEST] TP4 KV replication spans on attn_k / attn_v vs TP2...\n");
    MetaBuild mb_seed;
    mb_seed.finish(false, false, false);
    reg_bolt_exl3i(mb_seed, kHeadExl3Natural, kSharedBf16);
    MetaBuild mb;
    RadModelMeta* m = mb.finish(false, false, true);

    /* Find first attention layer */
    int attn_l = -1;
    for (int l = 0; l < 88; ++l)
        if (mb.kinds[(size_t)l] == "attention") { attn_l = l; break; }
    assert(attn_l >= 0);

    const std::string k_rec = "blk." + std::to_string(attn_l) + ".attn_k.weight.record";
    const std::string k_svh = "blk." + std::to_string(attn_l) + ".attn_k.weight.svh";
    const std::string k_suh = "blk." + std::to_string(attn_l) + ".attn_k.weight.suh";

    for (int rank = 0; rank < 4; ++rank) {
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(rank, 4, 128, 0);
        assert(nemotronh_exl3::declare(&b, m, &ctx) == RAD_OK);
        const int64_t want_lo = (rank / 2) * 128;
        const int64_t want_hi = want_lo + 128;
        bool saw_rec = false, saw_svh = false, saw_suh = false;
        for (const auto& w : b.weights) {
            if (w.name == k_rec) {
                saw_rec = true;
                assert(w.span_set && w.span_lo == want_lo / 16 && w.span_hi == want_hi / 16);
            } else if (w.name == k_svh) {
                saw_svh = true;
                assert(w.span_set && w.span_lo == want_lo && w.span_hi == want_hi);
            } else if (w.name == k_suh) {
                saw_suh = true;
                assert(!w.span_set);
            }
        }
        assert(saw_rec && saw_svh && saw_suh);
    }

    /* TP2: even KV shard, span_set == false */
    {
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(0, 2, 128, 0);
        assert(nemotronh_exl3::declare(&b, m, &ctx) == RAD_OK);
        for (const auto& w : b.weights) {
            if (w.name == k_rec || w.name == k_svh) assert(!w.span_set);
        }
    }
}

void test_shared_experts_bf16_and_exl3() {
    std::printf("[TEST] Shared expert BF16 + EXL3-V3 across TP1/2/4 (5376 col-span)...\n");
    MetaBuild mb_seed;
    mb_seed.finish(false, false, false);

    int moe_l = -1;
    for (int l = 0; l < 88; ++l)
        if (mb_seed.kinds[(size_t)l] == "moe") { moe_l = l; break; }
    assert(moe_l >= 0);
    const std::string dn_rec = "blk." + std::to_string(moe_l) + ".ffn_down_shexp.weight.record";
    const std::string dn_suh = "blk." + std::to_string(moe_l) + ".ffn_down_shexp.weight.suh";
    const std::string dn_svh = "blk." + std::to_string(moe_l) + ".ffn_down_shexp.weight.svh";
    const std::string dn_bf16 = "blk." + std::to_string(moe_l) + ".ffn_down_shexp.weight";

    const int64_t tp4_lo[4] = { 0, 1408, 2816, 4096 };
    const int64_t tp4_hi[4] = { 1408, 2816, 4096, 5376 };

    for (SharedMode sm : { kSharedBf16, kSharedExl3, kSharedMixedF16 }) {
        reg_bolt_exl3i(mb_seed, kHeadExl3R16, sm == kSharedBf16 ? kSharedBf16 : kSharedExl3);
        MetaBuild mb;
        RadModelMeta* m = mb.finish(false, false, false);
        for (const auto& it : V3_MAP) {
            if (it.first == "output.weight") continue;
            if (sm == kSharedMixedF16 &&
                (it.first.find("shexp") != std::string::npos)) {
                mb.kv("exl3.act." + it.first, "f16");
            } else {
                mb.kv("exl3.act." + it.first, "a8g128");
            }
        }
        m = mb.finish(false, false, false);

        for (int world : { 1, 2, 4 }) {
            const int n_ranks = (world == 4) ? 4 : 1;
            for (int rank = 0; rank < n_ranks; ++rank) {
                RadBuilder b{};
                RadBuildCtx ctx = make_ctx(rank, world, 512, 0);
                assert(nemotronh_exl3::declare(&b, m, &ctx) == RAD_OK);

                if (sm == kSharedBf16) {
                    bool saw = false;
                    for (const auto& w : b.weights) {
                        if (w.name == dn_bf16) {
                            saw = true;
                            if (world == 4) {
                                assert(w.span_set && w.span_lo == tp4_lo[rank] &&
                                       w.span_hi == tp4_hi[rank]);
                            } else {
                                assert(!w.span_set);
                            }
                        }
                    }
                    assert(saw);
                } else {
                    bool saw_r = false, saw_su = false, saw_sv = false;
                    for (const auto& w : b.weights) {
                        if (w.name == dn_rec) {
                            saw_r = true;
                            if (world == 4) {
                                assert(w.span_set &&
                                       w.span_lo == exl3i_row_words(tp4_lo[rank], 64) &&
                                       w.span_hi == exl3i_row_words(tp4_hi[rank], 64));
                            } else {
                                assert(!w.span_set);
                            }
                        } else if (w.name == dn_suh) {
                            saw_su = true;
                            if (world == 4) {
                                assert(w.span_set && w.span_lo == tp4_lo[rank] &&
                                       w.span_hi == tp4_hi[rank]);
                            } else {
                                assert(!w.span_set);
                            }
                        } else if (w.name == dn_svh) {
                            saw_sv = true;
                            assert(!w.span_set);
                        }
                    }
                    assert(saw_r && saw_su && saw_sv);
                }

                /* Verify LatentMoE AQ plane count: 2 planes only when both fc1 & sh_up are a8g128. */
                int aq_2plane = 0, aq_1plane = 0;
                for (const auto& op : b.ops) {
                    if (op.op != EXL3I_OP_ACTQ) continue;
                    std::string form;
                    long long planes = 0, res = 0;
                    for (const auto& pr : op.p) {
                        if (pr.key == "form") form = pr.sval;
                        if (pr.key == "planes") planes = pr.ival;
                        if (pr.key == "res") res = pr.ival;
                    }
                    if (form == "xb" || res != 0) continue;
                    if (planes == 2) ++aq_2plane;
                    if (planes == 1) ++aq_1plane;
                }
                if (sm == kSharedExl3) {
                    assert(aq_2plane == 80 && aq_1plane == 0);
                } else {
                    assert(aq_2plane == 40 && aq_1plane == 40);
                }

                auto pf = rad_fake::kit(b, {}, { 512 }, 512);
                auto dc = rad_fake::kit(b, { 1 }, {});
                auto v = rad_fake::run_passes(b, nemotronh_exl3::step,
                                              { pf.get(), dc.get() }, rank, world);
                CHECK_PASSES(b, v);

                /* Crucial ordering invariant: sh_up must be issued BEFORE fc2 overwrites w.h. */
                if (rank == 0 && world == 1) {
                    const std::string sh_up_nm = (sm == kSharedBf16)
                        ? ("blk." + std::to_string(moe_l) + ".ffn_up_shexp.weight")
                        : ("blk." + std::to_string(moe_l) + ".ffn_up_shexp.weight.record");
                    const std::string fc2_nm =
                        "blk." + std::to_string(moe_l) + ".ffn_latent_out.weight.record";
                    int idx_sh_up = -1, idx_fc2 = -1;
                    for (size_t ii = 0; ii < v[0]->issues.size(); ++ii) {
                        const RecOp* o = b.op_of(v[0]->issues[ii].op);
                        if (!o || o->w.empty()) continue;
                        const std::string& wn = b.weights[o->w[0] - 1].name;
                        if (wn == sh_up_nm) idx_sh_up = (int)ii;
                        if (wn == fc2_nm) idx_fc2 = (int)ii;
                    }
                    assert(idx_sh_up >= 0 && idx_fc2 >= 0 && idx_sh_up < idx_fc2);
                }
            }
        }
    }
}

void test_radio_present_and_fallback() {
    std::printf("[TEST] C-RADIO vision/video present vs text-only fallback...\n");
    MetaBuild mb_seed;
    mb_seed.finish(false, true, false);
    reg_bolt_exl3i(mb_seed, kHeadExl3R16, kSharedBf16);
    MetaBuild mb;
    RadModelMeta* m = mb.finish(false, true, true);

    /* Vision weights absent: clean text-only fallback, batch->enc fails explicitly. */
    HAS_RADIO_WEIGHTS = 0;
    {
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(0, 1, 128, 0, 256);
        assert(nemotronh_exl3::declare(&b, m, &ctx) == RAD_OK);
        assert(b.encoder_name.empty());
        assert(!nemotronh_exl3::g_models[0]->radio.on);

        RadCtx c{};
        c.b = &b;
        RadBatch enc{};
        enc.enc = 1;
        enc.enc_n_patch = 21;
        enc.enc_n_seg = 1;
        nemotronh_exl3::step(&c, &enc);
        assert(!c.step_fail.empty());
    }

    /* Vision weights present: C-RADIO declares vision+video encoder and executes step cleanly. */
    HAS_RADIO_WEIGHTS = 1;
    {
        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(0, 1, 128, 0, 256);
        assert(nemotronh_exl3::declare(&b, m, &ctx) == RAD_OK);
        assert(b.encoder_name == "vision");
        assert(b.encoder.modalities == (RAD_MM_IMAGE | RAD_MM_VIDEO));
        assert(b.encoder.merge == 4);
        assert(nemotronh_exl3::g_models[0]->radio.on);

        const int64_t S = 1, gh = 4, gw = 4, npre = 5, Pn = S * (npre + gh * gw);
        const int64_t patch_dim = nemotronh_exl3::g_models[0]->radio.patch_dim;
        std::vector<uint16_t> pix((size_t)(Pn * patch_dim), 0);
        std::vector<int32_t> coord((size_t)(4 * Pn), 0);
        int32_t cu[2] = { 0, (int32_t)Pn };
        int32_t seg_h[1] = { (int32_t)gh }, seg_w[1] = { (int32_t)gw };
        RadBatch enc{};
        enc.enc = 1;
        enc.enc_n_patch = Pn;
        enc.enc_n_seg = S;
        enc.enc_seg_h = seg_h;
        enc.enc_seg_w = seg_w;
        enc.enc_pixels = pix.data();
        enc.enc_coord = coord.data();
        enc.enc_cu = cu;

        RadCtx c{};
        c.b = &b;
        c.batch = &enc;
        nemotronh_exl3::step(&c, &enc);
        assert(c.step_fail.empty());
        assert(report_lint(lint_step(b, { &c })) == 0);
    }
    HAS_RADIO_WEIGHTS = 0;
}

void test_lilicorr_head_modes() {
    std::printf("[TEST] Dflash2(lili=1) + LiliCorrEXL3 with BF16, natural exl3i, and R16 exl3i...\n");
    MetaBuild mb_seed;
    mb_seed.finish(true, false, false);

    struct Case { HeadMode hm; int world; };
    const Case cases[] = {
        { kHeadBf16, 1 },
        { kHeadBf16, 4 },
        { kHeadExl3Natural, 1 },
        { kHeadExl3Natural, 4 },
        { kHeadExl3R16, 4 }
    };

    for (const Case& cs : cases) {
        reg_bolt_exl3i(mb_seed, cs.hm, kSharedExl3);
        MetaBuild mb;
        RadModelMeta* m = mb.finish(true, false, true);

        RadBuilder b{};
        RadBuildCtx ctx = make_ctx(0, cs.world, 512, 7, 0);
        assert(nemotronh_exl3::declare(&b, m, &ctx) == RAD_OK);
        assert(b.drafter_name == "lilicorr");
        assert(b.drafter.kind == RAD_DRAFT_BLOCK);
        assert(b.drafter.depth == 7);
        assert(b.drafter.block == 8);
        assert(b.drafter.mask_token == 2);

        const auto& mod = *nemotronh_exl3::g_models[0];
        const bool expect_repl = (cs.hm == kHeadExl3R16 && cs.world > 1);
        assert(mod.wt_head.replicated == expect_repl);
        assert(mod.lili.head_repl == expect_repl);

        /* Verify lili_logits width, sample_logprobs vocab_off, all_gather, and lili_cand world. */
        const RecBuf* llog = nullptr;
        for (const auto& bf : b.bufs) {
            if (bf.name == "lili_logits") { llog = &bf; break; }
        }
        assert(llog != nullptr);
        assert(llog->d.shape[1] == (expect_repl || cs.world == 1 ? 131072 : 131072 / cs.world));

        bool saw_sample_lp = false, saw_vocab_off = false, saw_lili_cand = false;
        int64_t cand_world = -1, lp_nvocab = -1;
        bool saw_sgath_op = false;
        for (const auto& op : b.ops) {
            if (op.op == "sample_logprobs") {
                saw_sample_lp = true;
                for (const auto& pr : op.p) {
                    if (pr.key == "n_vocab") lp_nvocab = pr.ival;
                    if (pr.key == "vocab_off") saw_vocab_off = true;
                }
            } else if (op.op == "all_gather") {
                for (const auto& buf : op.reads) {
                    if (b.bufs[buf - 1].name == "lili_stats") saw_sgath_op = true;
                }
            } else if (op.op == "lili_cand") {
                saw_lili_cand = true;
                for (const auto& pr : op.p) {
                    if (pr.key == "world") cand_world = pr.ival;
                }
            }
        }
        assert(saw_sample_lp && saw_lili_cand);
        if (expect_repl) {
            assert(lp_nvocab == 131072);
            assert(!saw_vocab_off);
            assert(!saw_sgath_op);
            assert(cand_world == 1);
        } else if (cs.world > 1) {
            assert(lp_nvocab == 131072 / cs.world);
            assert(saw_vocab_off);
            assert(saw_sgath_op);
            assert(cand_world == cs.world);
        } else {
            assert(lp_nvocab == 131072);
            assert(!saw_vocab_off);
            assert(!saw_sgath_op);
            assert(cand_world == 1);
        }

        /* Execute trunk verify + context pass + query pass. */
        auto tr = rad_fake::kit(b, { 8 }, {});
        auto cp = rad_fake::context_pass(b, *tr);
        auto qp = rad_fake::query_pass(b, 1, 8, 7);
        std::vector<int32_t> arows(1, 0);
        qp->b.anchor_rows = arows.data();

        auto v = rad_fake::run_passes(b, nemotronh_exl3::step,
                                      { tr.get(), cp.get(), qp.get() }, 0, cs.world);
        CHECK_PASSES(b, v);
    }
}

void test_multi_instance_and_shape_probe() {
    std::printf("[TEST] Multi-instance slot isolation + shape_probe + scope prefix...\n");
    MetaBuild mb_seed;
    mb_seed.finish(true, false, false);
    reg_bolt_exl3i(mb_seed, kHeadExl3R16, kSharedExl3);

    MetaBuild mb0, mb1;
    RadModelMeta* m0 = mb0.finish(true, false, true);
    RadModelMeta* m1 = mb1.finish(false, false, true);

    RadBuilder b0{}, b1{}, bp{};
    RadBuildCtx c0 = make_ctx(0, 1, 128, 7);
    RadBuildCtx c1 = make_ctx(0, 1, 128, 0); c1.slot_base = 1;
    RadBuildCtx cp = make_ctx(0, 1, 128, 0); cp.shape_probe = 1;

    assert(nemotronh_exl3::declare(&b0, m0, &c0) == RAD_OK);
    assert(nemotronh_exl3::declare(&b1, m1, &c1) == RAD_OK);
    assert(nemotronh_exl3::declare(&bp, m1, &cp) == RAD_OK);
    assert(nemotronh_exl3::g_models[0]->have_df == true);
    assert(nemotronh_exl3::g_models[1]->have_df == false);

    auto dc0 = rad_fake::kit(b0, { 1 }, {});
    auto dc1 = rad_fake::kit(b1, { 1 }, {});
    RadCtx r0{}; r0.b = &b0; r0.rank = 0; r0.world = 1; r0.slot_base = 0; r0.batch = &dc0->b;
    RadCtx r1{}; r1.b = &b1; r1.rank = 0; r1.world = 1; r1.slot_base = 1; r1.batch = &dc1->b;
    nemotronh_exl3::step(&r0, &dc0->b);
    nemotronh_exl3::step(&r1, &dc1->b);
    assert(r0.step_fail.empty() && r1.step_fail.empty());
    assert(report_lint(lint_step(b0, { &r0 })) == 0);
    assert(report_lint(lint_step(b1, { &r1 })) == 0);

    RadBuilder bs{};
    RadBuildCtx cs = make_ctx(0, 1, 128, 7);
    cs.shape_probe = 1;
    cs.scope = "s1";
    assert(nemotronh_exl3::declare(&bs, m0, &cs) == RAD_OK);
    bool has_res = false, has_dfsrc = false;
    for (const auto& bf : bs.bufs) {
        if (bf.name == "s1.residual") has_res = true;
        if (bf.name == "s1.dflash_src") has_dfsrc = true;
    }
    assert(has_res && has_dfsrc);
}

void test_control_vector() {
    std::printf("[TEST] Control vector (probe.control_vector_ok + HcProject declare/step)...\n");
    MetaBuild mb;
    RadModelMeta* m = mb.finish(false, false, true);
    reg_bolt_exl3i(mb, kHeadBf16, kSharedBf16);

    RadArchProbe pr{};
    assert(nemotronh_exl3::probe(m, &pr) == RAD_OK);
    assert(pr.control_vector_ok == 1);

    const int64_t n_layers = 6;
    const int64_t n_embd = 2688;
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
    RadBuildCtx ctx = make_ctx(0, 1, 64, 0);
    ctx.cvec = &cv;
    assert(nemotronh_exl3::declare(&b, m, &ctx) == RAD_OK);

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
    nemotronh_exl3::step(&rc, &dc->b);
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
    nemotronh_exl3::step(&rc2, &dc2->b);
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
    test_probe_and_puzzle_88_tp();
    test_refusals();
    test_tp4_kv_replication();
    test_shared_experts_bf16_and_exl3();
    test_radio_present_and_fallback();
    test_lilicorr_head_modes();
    test_multi_instance_and_shape_probe();
    test_control_vector();
    assert(radtest::failures().load() == 0);
    std::printf("nemotronh_exl3_test: all checks passed\n");
    return 0;
}
