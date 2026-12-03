# Path A · Desk handoff

Worktree `/run/media/adam-zhang/LAB/Projects/hy4-loop-adapter/.worktrees/plugin`, branch `plugin`. The archive is the complete keptn r3.1 tracked source at `09d77fc18ff38d6928e073b4c6503e548e6fc92a`, with matching LICENSE and NOTICE. The checked-out copy in `.cache/upstream-r3.1` is the pristine graph-test baseline. The worktree's `/.cache/` ignore rule keeps it, future release assets, and build output out of git.

## Runtime configuration

| Variable | Default | Accepted values and behavior |
|---|---|---|
| `RADIANCE_LOOP_PASSES` | `1` | Total passes, 1–8. T=1 declares and issues the r3.1 graph and ignores the other loop settings. |
| `RADIANCE_LOOP_CORE` | `11-20` | Zero-based inclusive `START-END`, up to 32 layers. The internal end is exclusive, as in the adapter contract. |
| `RADIANCE_LOOP_DAMP` | `1` | Static scalar in [0, 1], fixed at declare time. Each repeated block or layer writes `h_in + λ*(h_result - h_in)` in F32 and rounds once to BF16. At λ=1 the blend is omitted. At λ=0 the input's bits are restored and the pass still writes its own KV. |
| `RADIANCE_LOOP_MODE` | `block` | `block` repeats the core in sequence. `layer` finishes each layer's repeats before advancing to the next layer. |
| `RADIANCE_LOOP_ROUTE` | `fresh` | `fresh` scores each pass. `reuse` captures pass 0's IDs and weights by token, then reuses them and runs the scatter on each repeat. Shared and routed expert projections still run. |
| `RADIANCE_LOOP_ENGRAM` | `anchor` | `anchor` adds the entry Engram once and rejects a core with another Engram inside. `pass0` permits internal Engrams and adds them on pass 0 only. `every` reapplies each core Engram's input-dependent gate using its cached projected key, value and mask. Token history advances in pass 0 only. |

Each repeated Attn/Indexer copy uses `64 + (pass-1)*32 + (layer-core_start)` for its KV operands. It binds to the real layer's sparse or sliding latent group and, for sparse layers, to the indexer keys and tail groups. Copies share the original weight handles. There is one Engram history binding. The previous-stream snapshot is reused for damping. A tail-0 iHC junction leaves the wide stream ready at the core entry and at each repeat boundary. The core entry produces its own attention input codes on every visit. Buffers touched by repeated operations are kept outside transient aliasing, including buffers referenced through SDK helpers.

T≥2 uses serial prefill, resident KV and full final-layer rows. Use `num-speculative-tokens: 0`, `kv-resident: 0` or omit it, and leave calibration disabled. The r3.1 kernel libraries remain part of the deployment. The optional damping-file hot reload A6 is omitted. Path B's tensor contract is unchanged.

## Build lane · 30–45 min budget

Start after G0 and after the PM opens the build lane. Expect 5–10 min for the first architecture and loop-kernel build, plus graph test compilation and follow-up incremental builds. Build time is estimated.

```bash
cd /run/media/adam-zhang/LAB/Projects/hy4-loop-adapter/.worktrees/plugin
findmnt -M /run/media/adam-zhang/LAB
cmake -S plugin/path-a -B .cache/path-a -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DHY4_LOOP_GRAPH_TESTS=ON -DHY4_STOCK_SOURCE="$PWD/.cache/upstream-r3.1"
ninja -C .cache/path-a -j32
# Use -j16 if another non-GPU task is competing. The build and GPU lanes run separately.
.cache/path-a/hy4_loop_graph_stock > .cache/stock.graph
.cache/path-a/hy4_loop_graph_fork --fingerprint > .cache/t1.graph
diff -u .cache/stock.graph .cache/t1.graph
.cache/path-a/hy4_loop_graph_fork
.cache/path-a/hy4_loop_lerp_test .cache/path-a/radiance_home/kernels/hy4loop.so
```

The fake tests cover TP1/2/4 fingerprints at T=1 and compare the shared golden traversal with both the declared schedule and KV store order. Loop cases exercise the rotated-int8 core entry, interior Engram pass0 and anchor refusal, block and layer traversal, route reuse, λ=0 and λ=1, and a repeated final layer. The real u3 load and GPU run determine kernel compatibility, memory fit and output parity.

Prepare an independent loop home after G0 unpacked its release. Use the shell variables from G0.

```bash
cd "$WT"
LOOP_HOME=$WT/.cache/loop-home
plugin/tools/make_loop_home.sh .cache/path-a "$OOT" "$LOOP_HOME"
"$BIN/rad-info" --plugins --home "$LOOP_HOME:$STOCK_HOME"
sed 's/libr4d_hy4flash,libavx,exl3i/libr4d_hy4flash,libavx,exl3i,hy4loop/' \
  "$G0/ram.yaml" > "$G0/path-a.yaml"
```

Pass `RADIANCE_HOME="$LOOP_HOME:$STOCK_HOME"` and the loop environment settings as extra arguments to the G0 launch helper. Use the verified disk configuration if that was the viable G0 placement. Keep the same kernel set, port, TP, selected devices and test inputs for the pairwise checks.

## GPU lane · About 70 min for the first gate, then about 5½ h for the sweep

1. Run `.cache/path-a/hy4_loop_lerp_test .cache/path-a/radiance_home/kernels/hy4loop.so --device` on one leased card. Expect the padded, in-place BF16 output to match the reference bitwise.
2. Compare pristine r3.1 G0 to Path A at T=1 using the same configs and the five greedy requests. Compare issue/graph fingerprints from the build lane and the greedy tokens and logprobs from the two server runs. Matching text alone does not demonstrate full-logit bit identity.
3. Run the [zero-damping TP2 comparison](G0-RUNBOOK.md#path-a-gpu-gate--zero-damping-parity-about-10-extra-min).
4. Run T=2 with core 11–20, block mode, anchor Engram and λ=0.5. Record the T=1 versus T=2 planner fit and `--debug-graph` arena deltas. Check short prompts, and a prompt longer than 512 tokens and one above the sparse-index threshold. Run once each for fresh and reuse routing. Compare generated tokens/s at one and eight clients against T=1. Record any driver, dispatch, or per-pass cache errors before a sweep.
5. If the gate passes, use the core, damping, mode and routing grid in the project brief. Set `RADIANCE_LOOP_ENGRAM=pass0` or `every` for cores with an Engram behind the start. Repeat shortlist measurements and record the config with each result.

The first gate estimate includes model restarts. Total Path A GPU time is estimated at 6–6½ hours, in addition to 45–75 minutes for G0.

## Desk verification

Six syntax invocations passed across five C++/HIP files, including both graph-test variants. The shell helper passed `bash -n`. All ten pure-Python golden tests passed after the review fixes. See `fix-checks.log` for the rerun. No configure, build, linked test, GPU execution, model load or server launch was performed in the desk lane. The command and output log is in `checks.log`.
