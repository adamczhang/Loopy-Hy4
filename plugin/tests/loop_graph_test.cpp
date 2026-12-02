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
    meta.n_layers = 5;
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
        {"layer_types", "sliding_attention deepseek_sparse_attention sliding_attention sliding_attention sliding_attention"},
        {"mlp_layer_types", "dense sparse sparse sparse sparse"},
        {"engram_layer_ids", "2 4"}, {"engram_max_ngram_size", "2"},
        {"engram_n_head_per_ngram", "1"}, {"engram_n_embed_per_ngram", "128"},
        {"engram_layer_head_vocab_sizes.2", "17"},
        {"engram_layer_head_vocab_sizes.4", "19"}, {"engram_pad_id", "0"},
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

struct TestCase {
    const char* schedule;
    int start, last, passes;
    bool layer_mode;
    const char* damp;
    const char* route;
    const char* engram;
    bool rotated_entry = false;
    bool refusal = false;
};

#ifndef HY4_GRAPH_STOCK
struct ScheduleRow {
    std::string_view name;
    hyv4flash::LoopStep step;
};
constexpr ScheduleRow golden_schedule[] = {
#define LOOP_STEP(name, layer, pass, save, damp) {#name, {layer, pass, save, damp}},
#include "loop_schedule_cases.inc"
#undef LOOP_STEP
};

bool check_schedule(const TestCase& tc, const hyv4flash::Model& m) {
    const auto steps = hyv4flash::loop_schedule(m.loop, (int)m.layers.size());
    size_t at = 0;
    for (const auto& row : golden_schedule) {
        if (row.name != tc.schedule) continue;
        if (at == steps.size()) return false;
        const auto& a = steps[at++];
        const auto& e = row.step;
        if (a.layer != e.layer || a.pass != e.pass || a.save_input != e.save_input ||
            a.damp_output != e.damp_output)
            return false;
    }
    return at == steps.size();
}

bool check_bindings(const RadBuilder& b, const RadCtx& c, const TestCase& tc) {
    const std::set<std::pair<int, rad_kvgroup>> bindings(b.binds.begin(), b.binds.end());
    std::map<std::pair<int, rad_kvgroup>, size_t> issues;
    for (const RecIssue& issue : c.issues)
        for (const RadOperand& operand : issue.opd)
            if (operand.kind == RAD_OPK_KV)
                ++issues[{(int)operand.offset, operand.handle}];
    for (int p = 1; p < tc.passes; ++p)
        for (int l = tc.start; l <= tc.last; ++l) {
            const int id = 64 + (p - 1) * 32 + (l - tc.start);
            size_t groups = 0;
            for (const auto& [base, group] : bindings) {
                if (b.kv_groups[group - 1].d.kind == RAD_KV_CONV) {
                    if (bindings.count({id, group}) || issues[{id, group}]) return false;
                    continue;
                }
                if (base != l) continue;
                ++groups;
                if (!bindings.count({id, group}) || !issues[{id, group}] ||
                    issues[{id, group}] != issues[{l, group}])
                    return false;
            }
            if (groups != (l == 1 ? 3u : 1u)) return false;
        }
    return true;
}

bool check_issue_order(const RadBuilder& b, const RadCtx& c, const hyv4flash::Model& m,
                       const TestCase& tc) {
    const auto& entry = m.layers[tc.start].attn.q_a;
    if (tc.rotated_entry &&
        (!entry.form.i8 || !entry.form.rot || entry.form.g8 != rad::arch::RAD_SCALE_GROUP ||
         entry.fed || !entry.op_q || m.layers[tc.start - 1].j_end.tail))
        return false;

    // Compare cache-store order and the save/blend placement in the actual issue trace.
    // Negative entries mark the two damping operations and the LM head.
    std::vector<int> expected, issued;
    for (const auto& row : golden_schedule) {
        if (row.name != tc.schedule) continue;
        const auto& s = row.step;
        if (s.save_input && m.loop.damp != 1) expected.push_back(-1);
        expected.push_back(s.pass ? 64 + (s.pass - 1) * 32 + s.layer - tc.start : s.layer);
        if (s.damp_output && m.loop.damp != 1) expected.push_back(-2);
    }

    expected.push_back(-3);
    std::map<rad_op, int64_t> issued_rows;
    size_t hashes = 0, gates = 0;
    bool entry_quantised = false;
    for (const auto& issue : c.issues) {
        if (issue.op == m.save_prev) issued.push_back(-1);
        if (issue.op == m.loop_lerp) issued.push_back(-2);
        const auto* op = b.op_of(issue.op);
        if (!op) return false;
        hashes += op->op == "engram_ids";
        gates += op->op == "engram_gate";
        if (issue.op == m.op_head) issued.push_back(-3);
        issued_rows[issue.op] += issue.n;
        if (tc.rotated_entry && issue.op == entry.op_q) entry_quantised = true;
        if (tc.rotated_entry && issue.op == entry.op && !entry_quantised) return false;
        if (op->op != "kv_store" && op->op != "mla_row_norm_rope_store") continue;
        for (const auto& operand : issue.opd) {
            if (operand.kind != RAD_OPK_KV) continue;
            const int id = (int)operand.offset;
            if (tc.rotated_entry && (id == tc.start || (id >= 64 && (id - 64) % 32 == 0)) &&
                !entry_quantised)
                return false;
            issued.push_back(id);
        }
        entry_quantised = false;
    }
    const size_t expected_gates = 2 + (std::string_view(tc.engram) == "every" ? tc.passes - 1 : 0);
    if (m.loop.reuse_routes) {
        for (int l = tc.start; l <= tc.last; ++l) {
            const auto& route = m.layers[l].ffn.moe.loop_route;
            const int64_t rows = c.batch->n_tok;
            if (issued_rows[route.save_ids] != rows || issued_rows[route.save_weights] != rows ||
                issued_rows[route.load_ids] != rows * (tc.passes - 1) ||
                issued_rows[route.load_weights] != rows * (tc.passes - 1))
                return false;
        }
    }
    return issued == expected && hashes == 2 && gates == expected_gates &&
           ((m.save_prev != 0 && m.loop_lerp != 0) == (m.loop.damp != 1));
}
#endif

bool run(int world, int rank, const TestCase& tc) {
    const std::string count = std::to_string(tc.passes);
    const std::string core = std::to_string(tc.start) + "-" + std::to_string(tc.last);
    setenv("RADIANCE_LOOP_PASSES", count.c_str(), 1);
    setenv("RADIANCE_LOOP_CORE", core.c_str(), 1);
    setenv("RADIANCE_LOOP_DAMP", tc.damp, 1);
    setenv("RADIANCE_LOOP_MODE", tc.layer_mode ? "layer" : "block", 1);
    setenv("RADIANCE_LOOP_ROUTE", tc.route, 1);
    setenv("RADIANCE_LOOP_ENGRAM", tc.engram, 1);
    setenv("RADIANCE_HY4_FUSE_JUNCTION_Q", "1", 1);

    MetaKV kv(fixture());
    set_meta(kv);
    RadBuilder builder;
    set_encodings(builder);
    if (tc.rotated_entry) {
        RadEncoding q = rad_enc_affine(RAD_I8, RAD_BF16, 1, 128);
        rad_enc_copy_str(q.transform, "fwht128");
        builder.encs.emplace_back("blk." + std::to_string(tc.start) + ".attn_q_a.weight", q);
    }
    RadBuildCtx config = build_ctx(rank, world);
    config.kv_dtype = RAD_BF16;
    const int rc = hyv4flash::declare(&builder, kv.meta(), &config);
    if (tc.refusal) {
        if (rc == RAD_E_UNSUPPORTED && builder.ops.empty()) return true;
        std::fprintf(stderr, "expected anchor refusal before declaring ops, got %d\n", rc);
        return false;
    }
    if (rc != RAD_OK) {
        std::fprintf(stderr, "declare failed: TP%d rank %d T=%d (%d)\n", world, rank, tc.passes, rc);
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
    if (tc.passes == 1) {
        std::printf("TP%d rank %d graph=%016llx trace=%016llx\n", world, rank,
                    (unsigned long long)graph_hash(builder),
                    (unsigned long long)issue_hash(builder, steps, kits));
    }
#ifndef HY4_GRAPH_STOCK
    const auto& m = *hyv4flash::models[rad_build_slot(&config)];
    ok = check_schedule(tc, m) && ok;
    if (tc.passes > 1)
        for (const auto& step : steps)
            ok = check_bindings(builder, *step, tc) && check_issue_order(builder, *step, m, tc) && ok;
#endif
    if (!ok) std::fprintf(stderr, "graph failed: TP%d rank %d %s, core %s, damping %s, route %s, Engram %s\n",
                         world, rank, tc.schedule, core.c_str(), tc.damp, tc.route, tc.engram);
    return ok;
}

} // namespace

int main(int argc, char**) {
    bool ok = true;
    for (int world : {1, 2, 4})
        for (int rank = 0; rank < world; ++rank) {
            ok = run(world, rank, {"stock", 1, 2, 1, false, "0.5", "fresh", "anchor"}) && ok;
#ifndef HY4_GRAPH_STOCK
            if (argc == 1) {
                const TestCase cases[] = {
                    {"block2", 1, 2, 2, false, "0", "fresh", "anchor"},
                    {"block3", 1, 2, 3, false, "0.5", "reuse", "anchor"},
                    {"layer2", 1, 2, 2, true, "0.5", "fresh", "anchor"},
                    {"layer3", 1, 2, 3, true, "0.5", "reuse", "every"},
                    {"interior", 2, 3, 2, false, "0.5", "reuse", "pass0", true},
                    {"last", 2, 4, 2, false, "1", "fresh", "pass0"},
                    {"interior", 2, 3, 2, false, "0.5", "fresh", "anchor", false, true},
                };
                for (const auto& tc : cases) ok = run(world, rank, tc) && ok;
            }
#endif
        }
    return ok ? 0 : 1;
}
