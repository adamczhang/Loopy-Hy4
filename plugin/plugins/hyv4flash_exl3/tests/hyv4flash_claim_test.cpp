/* hyv4flash_claim_test.cpp -- verify ABI 46 claim exports, probe, and declare contracts for hyv4flash.so via dlopen. */
#include <rad_abi.h>
#include <rad_builder.h>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <string>
#include <vector>

extern "C" RadBuilder* oot_claim_builder_new(void);
extern "C" void oot_claim_builder_free(RadBuilder* b);

namespace {

int FAILS = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        ++FAILS;
        std::fprintf(stderr, "FAIL: %s\n", what);
    }
}

struct MetaPack {
    RadModelMeta m{};
    std::vector<std::string> keys, vals;
    std::vector<const char*> kp, vp;

    void kv(const std::string& k, const std::string& v) {
        keys.push_back(k);
        vals.push_back(v);
    }

    const RadModelMeta* build() {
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

void init_hy4_meta(MetaPack& p, bool with_vision) {
    p = MetaPack{};
    p.m.arch_id = "hyv4flash";
    p.m.name = "hy4-flash-unit";
    p.m.quant = "";
    p.m.n_layers = 1;
    p.m.n_embd = 128;
    p.m.n_head = 4;
    p.m.n_head_kv = 4;
    p.m.head_dim = 32;
    p.m.n_ff = 64;
    p.m.n_vocab = 64;
    p.m.n_ctx_train = 4096;
    p.m.rms_eps = 1e-6f;
    p.m.rope_theta = 1e4f;
    p.m.rope_scale = 1.0f;

    p.kv("hc_mult", "2");
    p.kv("q_lora_rank", "32");
    p.kv("kv_lora_rank", "32");
    p.kv("num_attention_heads", "4");
    p.kv("qk_nope_head_dim", "16");
    p.kv("qk_rope_head_dim", "16");
    p.kv("v_head_dim", "16");
    p.kv("intermediate_size", "64");
    p.kv("sliding_window", "16");
    p.kv("use_mla", "1");
    p.kv("gated_mla", "1");
    p.kv("learnable_sink", "1");
    p.kv("sandwich_norm", "1");
    p.kv("enable_ihc", "1");
    p.kv("use_dsa", "1");
    p.kv("use_compressed_indexer", "1");
    p.kv("attention_bias", "0");
    p.kv("moe_router_use_sigmoid", "1");
    p.kv("moe_router_enable_expert_bias", "1");
    p.kv("layer_types", "sliding_attention");
    p.kv("mlp_layer_types", "dense");

    if (with_vision) {
        p.kv("vision_config.num_hidden_layers", "27");
        p.kv("vision_config.spatial_merge_size", "2");
    }
    p.build();
}

void check_probe_and_declare(void* h) {
    using ProbeFn = int (*)(const RadModelMeta*, RadArchProbe*);
    using DeclareFn = int (*)(RadBuilder*, const RadModelMeta*, const RadBuildCtx*);
    const auto probe_fn = reinterpret_cast<ProbeFn>(dlsym(h, "rad_arch_probe"));
    const auto declare_fn = reinterpret_cast<DeclareFn>(dlsym(h, "rad_arch_declare"));
    if (!probe_fn || !declare_fn) return;

    MetaPack text_meta;
    MetaPack vis_meta;
    MetaPack dfly_meta;
    init_hy4_meta(text_meta, false);
    init_hy4_meta(vis_meta, true);
    init_hy4_meta(dfly_meta, true);
    dfly_meta.kv("dfly_num_hidden_layers", "1");
    dfly_meta.build();

    /* AUD-21 + P2-9: enc_merge, DFly2 draft_depth/draft_depth_fixed, shape_probe_ok, chain_pays. */
    RadArchProbe p_text{};
    check(probe_fn(&text_meta.m, &p_text) == RAD_OK && p_text.enc_merge == 0 &&
          p_text.draft_depth == 0 && p_text.draft_depth_fixed == 0 &&
          p_text.shape_probe_ok == 1 && p_text.chain_pays == RAD_CHAIN_ALWAYS,
          "rad_arch_probe text-only fields (enc_merge=0, draft_depth=0, shape_probe_ok=1, chain_pays)");
    RadArchProbe p_vis{};
    check(probe_fn(&vis_meta.m, &p_vis) == RAD_OK && p_vis.enc_merge == 4 &&
          p_vis.draft_depth == 0 && p_vis.draft_depth_fixed == 0 &&
          p_vis.shape_probe_ok == 1 && p_vis.chain_pays == RAD_CHAIN_ALWAYS,
          "rad_arch_probe vision-only fields (enc_merge=4, draft_depth=0, shape_probe_ok=1, chain_pays)");
    RadArchProbe p_dfly{};
    check(probe_fn(&dfly_meta.m, &p_dfly) == RAD_OK && p_dfly.enc_merge == 4 &&
          p_dfly.draft_depth == 5 && p_dfly.draft_depth_fixed == 1 &&
          p_dfly.shape_probe_ok == 1 && p_dfly.chain_pays == RAD_CHAIN_ALWAYS,
          "rad_arch_probe dfly2+vision fields (enc_merge=4, draft_depth=5, draft_depth_fixed=1, shape_probe_ok=1, chain_pays)");

    /* AUD-01: declare() refuses RAD_I8 with RAD_E_UNSUPPORTED and accepts RAD_BF16. */
    RadBuildCtx ctx{};
    ctx.rank = 0;
    ctx.world_size = 1;
    ctx.max_tok = 16;
    ctx.max_seqs = 1;
    ctx.max_ctx = 64;

    ctx.kv_dtype = RAD_I8;
    RadBuilder* b_i8 = oot_claim_builder_new();
    check(declare_fn(b_i8, &text_meta.m, &ctx) == RAD_E_UNSUPPORTED,
          "rad_arch_declare refuses RAD_I8 with RAD_E_UNSUPPORTED");
    oot_claim_builder_free(b_i8);

    ctx.kv_dtype = RAD_BF16;
    RadBuilder* b_bf16 = oot_claim_builder_new();
    check(declare_fn(b_bf16, &text_meta.m, &ctx) == RAD_OK,
          "rad_arch_declare accepts RAD_BF16");
    oot_claim_builder_free(b_bf16);
}

void claims(const std::string& so, const char* want_id, const char* want_quant) {
    void* h = dlopen(so.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!h) {
        std::fprintf(stderr, "%s: %s\n", so.c_str(), dlerror());
        std::exit(2);
    }
    const auto ver_fn = reinterpret_cast<uint32_t (*)()>(dlsym(h, "rad_plugin_abi_version"));
    const auto id_fn = reinterpret_cast<const char* (*)()>(dlsym(h, "rad_arch_id"));
    const auto q_fn = reinterpret_cast<const char* (*)()>(dlsym(h, "rad_arch_quant"));
    const auto mi_fn = reinterpret_cast<int (*)()>(dlsym(h, "rad_arch_multi_instance"));
    const char* id = id_fn ? id_fn() : nullptr;
    const char* quant = q_fn ? q_fn() : nullptr;
    check(ver_fn != nullptr && ver_fn() == RAD_ABI_VERSION, "rad_plugin_abi_version == 46");
    check(id != nullptr && std::string(id) == want_id, "rad_arch_id");
    check(quant != nullptr && std::string(quant) == want_quant, "rad_arch_quant");
    check(mi_fn != nullptr && mi_fn() == 1, "rad_arch_multi_instance == 1");
    check(dlsym(h, "rad_plugin_info") != nullptr, "rad_plugin_info");
    check(dlsym(h, "rad_arch_declare") != nullptr, "rad_arch_declare");
    check(dlsym(h, "rad_arch_step") != nullptr, "rad_arch_step");
    check(dlsym(h, "rad_arch_probe") != nullptr, "rad_arch_probe");
    check(dlsym(h, "rad_arch_pass_key") != nullptr, "rad_arch_pass_key");
    check_probe_and_declare(h);
    dlclose(h);
}

}  /* namespace */

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s hyv4flash.so\n", argv[0]);
        return 2;
    }
    claims(argv[1], "hyv4flash", "");
    if (FAILS) {
        std::fprintf(stderr, "%d check(s) failed\n", FAILS);
        return 1;
    }
    return 0;
}
