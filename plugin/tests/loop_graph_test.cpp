// Compare the r3.1 and T=1 graphs on the same SDK recording fakes.
#define RAD_ARCH_NO_EXPORTS 1
#include "arch_fakes.h"

extern "C" int rad_stream_create(RadStream* out, int) {
    if (out) *out = nullptr;
    return RAD_OK;
}
extern "C" void rad_stream_destroy(RadStream) {}
extern "C" const char* rad_dev_last_error() { return ""; }

#include HY4_GRAPH_SOURCE

namespace {

using namespace rad_fake;

RadModelMeta fixture() {
    RadModelMeta meta{};
    meta.arch_id = "hyv4flash";
    meta.name = "hy4-loop-test";
    meta.quant = "";
    meta.n_layers = 4;
    meta.n_embd = 128;
    meta.n_head = meta.n_head_kv = 4;
    meta.head_dim = 32;
    meta.n_ff = 512;
    meta.n_expert = 8;
    meta.n_expert_used = 2;
    meta.n_vocab = 128;
    meta.n_ctx_train = 4096;
    meta.rms_eps = 1e-6f;
    meta.rope_theta = 1e4f;
    meta.rope_scale = 1;
    return meta;
}

void set_meta(MetaKV& kv) {
    const std::pair<const char*, const char*> pairs[] = {
        {"hc_mult", "4"}, {"q_lora_rank", "32"}, {"kv_lora_rank", "32"},
        {"num_attention_heads", "4"}, {"qk_nope_head_dim", "16"},
        {"qk_rope_head_dim", "16"}, {"v_head_dim", "16"}, {"intermediate_size", "512"},
        {"sliding_window", "512"}, {"index_n_heads", "4"}, {"index_head_dim", "128"},
        {"compressed_indexer_compress_ratio", "4"}, {"compressed_indexer_group_topk", "8"},
        {"use_mla", "1"}, {"gated_mla", "1"}, {"learnable_sink", "1"},
        {"sandwich_norm", "1"}, {"enable_ihc", "1"}, {"use_dsa", "1"},
        {"use_compressed_indexer", "1"}, {"attention_bias", "0"},
        {"moe_router_use_sigmoid", "1"}, {"moe_router_enable_expert_bias", "1"},
        {"moe_intermediate_size", "512"}, {"routed_expert_hidden_size", "128"},
        {"n_shared_experts", "1"},
        {"layer_types", "sliding_attention deepseek_sparse_attention sliding_attention sliding_attention"},
        {"mlp_layer_types", "dense sparse sparse sparse"},
        {"engram_layer_ids", "2"}, {"engram_max_ngram_size", "2"},
        {"engram_n_head_per_ngram", "1"}, {"engram_n_embed_per_ngram", "128"},
        {"engram_layer_head_vocab_sizes.2", "17"}, {"engram_pad_id", "0"},
    };
    for (const auto& [key, value] : pairs) kv.set(key, value);
}

// Adapted from radiance-looped-qfn's IQR fixture, using u3's W4NL64 down projection.
void set_encodings(RadBuilder& b) {
    RadEncoding gate{};
    rad_enc_clear(&gate);
    rad_enc_copy_str(gate.scheme, "trellis");
    rad_enc_add_plane(&gate, "codes", RAD_U3, 1, 1);
    rad_enc_add_plane(&gate, "scale", RAD_F32, 1, 0);
    const int t = rad_enc_add_table(&gate, "trellis", RAD_I8, 1 << 16, 1);
    gate.plane[t].block[0] = 128;
    rad_enc_add_table(&gate, "trellis.mad", RAD_U32, 2, 1);
    rad_enc_add_plane(&gate, "scale.col", RAD_F32, 0, 128);
    rad_enc_copy_str(gate.transform, "fwht128");

    RadEncoding down = rad_enc_affine(RAD_U4, RAD_F8E4M3, 1, 64);
    rad_enc_add_plane(&down, "scale.1", RAD_F32, 0, 0);
    rad_enc_add_table(&down, "table", RAD_F32, 1, 16);
    rad_enc_copy_str(down.transform, "fwht128");
    b.encs = {{"ffn_gate_up_exps", gate}, {"ffn_down_exps", down}};
}

#ifndef HY4_GRAPH_STOCK
bool check_bindings(const RadBuilder& b, const RadCtx& c, int passes) {
    const std::set<std::pair<int, rad_kvgroup>> bindings(b.binds.begin(), b.binds.end());
    std::map<std::pair<int, rad_kvgroup>, size_t> issues;
    for (const RecIssue& issue : c.issues)
        for (const RadOperand& operand : issue.opd)
            if (operand.kind == RAD_OPK_KV)
                ++issues[{(int)operand.offset, operand.handle}];
    for (int p = 1; p < passes; ++p)
        for (int l : {1, 2}) {
            const int id = 64 + (p - 1) * 32 + (l - 1);
            size_t groups = 0;
            for (const auto& [base, group] : bindings) {
                if (base != l) continue;
                if (b.kv_groups[group - 1].d.kind == RAD_KV_CONV) {
                    if (bindings.count({id, group}) || issues[{id, group}]) return false;
                    continue;
                }
                ++groups;
                if (!bindings.count({id, group}) || !issues[{id, group}] ||
                    issues[{id, group}] != issues[{l, group}])
                    return false;
            }
            if (groups != (l == 1 ? 3u : 1u)) return false;
        }
    return true;
}
#endif

bool run(int world, int rank, int passes, bool layer_mode, bool reuse) {
    const std::string count = std::to_string(passes);
    setenv("RADIANCE_LOOP_PASSES", count.c_str(), 1);
    setenv("RADIANCE_LOOP_CORE", "1-2", 1);
    setenv("RADIANCE_LOOP_DAMP", "0.5", 1);
    setenv("RADIANCE_LOOP_MODE", layer_mode ? "layer" : "block", 1);
    setenv("RADIANCE_LOOP_ROUTE", reuse ? "reuse" : "fresh", 1);
    setenv("RADIANCE_LOOP_ENGRAM", layer_mode ? "every" : "anchor", 1);

    MetaKV kv(fixture());
    set_meta(kv);
    RadBuilder builder;
    set_encodings(builder);
    RadBuildCtx config = build_ctx(rank, world);
    config.kv_dtype = RAD_BF16;
    const int rc = hyv4flash::declare(&builder, kv.meta(), &config);
    if (rc != RAD_OK) {
        std::fprintf(stderr, "declare failed: TP%d rank %d T=%d (%d)\n", world, rank, passes, rc);
        return false;
    }
    const auto decode = kit(builder, {1, 1}, {});
    const auto prefill = kit(builder, {}, {64}, 128);
    decode->b.positions_h = decode->pos.data();
    prefill->b.positions_h = prefill->pos.data();
    const std::vector<const Kit*> kits = {decode.get(), prefill.get()};
    const auto steps = run_passes(builder, hyv4flash::step, kits, rank, world);
    bool ok = steps_ok(steps);
    for (const auto& step : steps)
        ok = report_lint(lint_step(builder, {step.get()})) == 0 && ok;
    if (passes == 1) {
        std::printf("TP%d rank %d graph=%016llx trace=%016llx\n", world, rank,
                    (unsigned long long)graph_hash(builder),
                    (unsigned long long)issue_hash(builder, steps, kits));
    }
#ifndef HY4_GRAPH_STOCK
    else {
        for (const auto& step : steps) {
            ok = check_bindings(builder, *step, passes) && ok;
            size_t lerps = 0, gates = 0, hashes = 0;
            for (const RecIssue& issue : step->issues) {
                const RecOp* op = builder.op_of(issue.op);
                if (!op) continue;
                lerps += op->op == "loop_lerp";
                gates += op->op == "engram_gate";
                hashes += op->op == "engram_ids";
            }
            ok = lerps == (size_t)(passes - 1) * (layer_mode ? 2 : 1) && ok;
            ok = gates == (size_t)(layer_mode ? passes : 1) && hashes == 1 && ok;
        }
    }
#endif
    if (!ok) std::fprintf(stderr, "graph failed: TP%d rank %d T=%d %s %s\n", world, rank, passes,
                          layer_mode ? "layer" : "block", reuse ? "reuse" : "fresh");
    return ok;
}

} // namespace

int main(int argc, char**) {
    bool ok = true;
    for (int world : {1, 2, 4})
        for (int rank = 0; rank < world; ++rank) {
            ok = run(world, rank, 1, false, false) && ok;
#ifndef HY4_GRAPH_STOCK
            if (argc == 1) {
                ok = run(world, rank, 2, false, false) && ok;
                ok = run(world, rank, 3, true, true) && ok;
            }
#endif
        }
    return ok ? 0 : 1;
}
