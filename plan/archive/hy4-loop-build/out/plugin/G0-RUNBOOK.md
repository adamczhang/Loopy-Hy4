# G0 · Stock Radiance 2.4.1 + keptn r3.1 on IQR-V4 u3

Prepared 2026-12-02 for RED-LINUX. Execute the CPU setup and three TP2 runs when the PM assigns the respective lanes. G0 uses the pristine r3.1 release architecture and kernels.

## CPU lane · Setup and registration (10–20 min)

Use Bash for these commands. The source package's Hy4 example and chat template are the upstream references.

```bash
set -euo pipefail
LAB=/run/media/adam-zhang/LAB
SERVE=/run/media/adam-zhang/SERVE
findmnt -M "$LAB"
findmnt -M "$SERVE"
WT=$LAB/Projects/hy4-loop-adapter/.worktrees/plugin
STOCK=$LAB/Projects/Radiance
BIN=$STOCK/build/bin
STOCK_HOME=$STOCK/build/radiance_home
MODEL=$SERVE/models/hf/keptn/hy4-flash-iqr-v4/hy4-flash-iqr-v4-u3.rad
G0=$WT/.cache/g0
TAG=exl3-2.4.1-r3.1
PKG=radiance-exl3-oot-$TAG-linux-x86_64-gfx1201
RELEASE=https://codeberg.org/keptn42/radiance-exl3-oot/releases/download/$TAG
mkdir -p "$G0"/{dl,pkg,runs}
git -C "$STOCK" describe --tags --always --dirty  # v2.4.1 (fe12b49a here)
test -x "$BIN/radiance"
test -r "$MODEL"
(
  cd "$G0/dl"
  curl --fail --show-error --location --max-filesize 100000000 -O "$RELEASE/$PKG.tar.gz"
  curl --fail --show-error --location -O "$RELEASE/$PKG.tar.gz.sha256"
  sha256sum -c "$PKG.tar.gz.sha256"
)
tar -xzf "$G0/dl/$PKG.tar.gz" -C "$G0/pkg"
OOT=$G0/pkg/$PKG
test -f "$OOT/architectures/hyv4flash.so"
test -f "$OOT/kernels/libr4d_hy4flash.so"
test -f "$OOT/kernels/exl3i.so"

"$BIN/rad-info" --plugins --home "$OOT:$STOCK_HOME" 2>&1 | tee "$G0/plugins.log"
grep -F hyv4flash "$G0/plugins.log"
"$BIN/rad-schemas" "$OOT/kernels/exl3i.so" "$OOT/kernels/libr4d_hy4flash.so" \
  "$STOCK_HOME"/kernels/*.so > "$G0/schemas.log" 2>&1
grep -E 'router_sigmoid_topk_scatter|rmsnorm_had_quant_i8g' "$G0/schemas.log"
```

Expect one effective `hyv4flash @ (unquantised)` claim from the overlay, kernel registration for `libr4d_hy4flash` and `exl3i`, and zero schema disagreements. If either stock or the overlay was replaced, verify the tag and SHA256 above before entering the GPU lane. The Codeberg release API listed the archive at 50,611,386 bytes.

Make three config variants. Keep the same model alias, port, input, batch settings and template to make comparisons meaningful.

```bash
PORT=18381
if ss -Hln "sport = :$PORT" | grep -q .; then
  printf 'Choose a free loopback port before continuing.\n' >&2
  exit 1
fi

cat > "$G0/ram.yaml" <<YAML
server:
  host: 127.0.0.1
  port: $PORT
  kernels: "libr4d_hy4flash,libavx,exl3i"
models:
  hy4-u3:
    model: $MODEL
    pin: true
    tp: 2
    p2p: on
    tp-wire: wht6
    placement: expert_tiered
    host-pool-mib: 22500
    max-model-len: 8192
    max-num-seqs: 8
    max-num-batched-tokens: 2048
    prefill-span: 2
    num-speculative-tokens: 0
    ngram-placement: ram
    embedding-placement: ram
    kv-cache-dtype: bf16
    mm-max-patches: 0
    override-chat-template: $OOT/examples/hy4-chat-template.jinja
YAML
sed 's/ngram-placement: ram/ngram-placement: disk/' "$G0/ram.yaml" > "$G0/disk.yaml"
sed 's/num-speculative-tokens: 0/num-speculative-tokens: 5/' "$G0/disk.yaml" > "$G0/draft.yaml"
cat >> "$G0/draft.yaml" <<'YAML'
    draft-coupling: on
    draft-window: adaptive
YAML
```

The RAM run follows upstream's 22,500 MiB host pool setting. Qualify headroom against the actual fit report and `MemAvailable` before repeating it. The sample deliberately leaves out upstream's example expert-profile path because its file is a placeholder. The context cap and batch size are set for the probes.

## GPU lane · Load, greedy, quality and throughput (45–75 min)

Expose only the two R9700 cards assigned by the PM. Use the approved ROCr device IDs or UUIDs for `ROCR_VISIBLE_DEVICES`; verify the server log shows TP2 on those cards and identifies the Hy4 plugin. Run the following in the same shell as setup. The helpers track only the PID started here.

```bash
: "${ROCR_VISIBLE_DEVICES:?Export the two leased ROCr device IDs first}"
BASE=http://127.0.0.1:$PORT
RADPID=
stop_rad() {
  if [[ -n "${RADPID:-}" ]]; then
    kill -TERM "$RADPID" 2>/dev/null || true
    wait "$RADPID" || true
    RADPID=
  fi
}
trap stop_rad EXIT
start_rad() {
  local config=$1 out=$2
  shift 2
  mkdir -p "$out"
  env -u RADIANCE_LOOP_PASSES RADIANCE_HY4_ENGRAM_EPS=f32 \
      RADIANCE_HOME="$OOT:$STOCK_HOME" "$@" "$BIN/radiance" --config "$config" \
      > "$out/server.log" 2>&1 &
  RADPID=$!
  for _ in $(seq 1 150); do
    kill -0 "$RADPID" 2>/dev/null || { tail -60 "$out/server.log"; return 1; }
    if curl -fsS --max-time 3 "$BASE/health?model=hy4-u3" > "$out/health.json" 2>/dev/null &&
       curl -fsS --max-time 3 "$BASE/v1/models" > "$out/models.json" 2>/dev/null &&
       jq -e '.data | any(.id == "hy4-u3")' "$out/models.json" >/dev/null; then
      return 0
    fi
    sleep 5
  done
  tail -60 "$out/server.log"
  return 1
}

cat > "$G0/prompts.txt" <<'PROMPTS'
What is 17 times 23? Give the integer first and one sentence explaining the multiplication.
Lucy has seven red and five green beads. She gives away three red beads. How many beads are left? Answer in one sentence.
Translate "The train arrives at noon." into French. Output only the translation.
Write a Python function named reverse_words that reverses the word order of a string using whitespace splitting. Include no dependencies.
Which is heavier, a kilogram of steel or a kilogram of feathers? Explain in one short sentence.
PROMPTS

probe_one() {
  local prompt=$1 path=$2 cap=$3 logprobs=${4:-false}
  jq -cn --arg p "$prompt" --argjson n "$cap" --argjson lp "$logprobs" \
    '{model:"hy4-u3",messages:[{role:"user",content:$p}],temperature:0,seed:12345,
      max_tokens:$n,stream:false,logprobs:$lp,chat_template_kwargs:{enable_thinking:false}}' |
    curl -fsS --max-time 120 -H 'Content-Type: application/json' -d @- \
      "$BASE/v1/chat/completions" > "$path"
  jq -e '.choices[0].message | (.content // "") | type == "string" and length > 0' "$path" >/dev/null
}
probe_five() {
  local out=$1 pass count prompt
  for pass in 1 2; do
    count=0
    while IFS= read -r prompt; do
      count=$((count + 1))
      probe_one "$prompt" "$out/p$pass-$count.json" 128
    done < "$G0/prompts.txt"
  done
  for count in $(seq 1 5); do
    diff -u <(jq -S '.choices[0]' "$out/p1-$count.json") \
            <(jq -S '.choices[0]' "$out/p2-$count.json")
  done
  jq -r '.choices[0].message.content' "$out"/p1-*.json | tee "$out/greedy.txt"
}
throughput() {
  local out=$1 clients=$2 begin end i pid
  local pids=()
  begin=$(date +%s%N)
  for i in $(seq 1 "$clients"); do
    probe_one "Run $i of $clients. Describe how a bicycle works in about 150 words." \
      "$out/load-$clients-$i.json" 128 &
    pids+=("$!")
  done
  for pid in "${pids[@]}"; do wait "$pid"; done
  end=$(date +%s%N)
  jq -s --argjson ns "$((end - begin))" \
    '{clients:length, aggregate_completion_tok_s:(map(.usage.completion_tokens)|add)*1e9/$ns,
      per_request_decode_tok_s:map(.timings.predicted_per_second),
      proposed:map(.timings.draft_n // 0)|add,
      accepted:map(.timings.draft_n_accepted // 0)|add}' "$out"/load-"$clients"-*.json |
    tee "$out/throughput-$clients.json"
}

start_rad "$G0/ram.yaml" "$G0/runs/ram"
probe_five "$G0/runs/ram"
throughput "$G0/runs/ram" 1
throughput "$G0/runs/ram" 8
stop_rad

start_rad "$G0/disk.yaml" "$G0/runs/disk"
probe_five "$G0/runs/disk"
diff -u "$G0/runs/ram/greedy.txt" "$G0/runs/disk/greedy.txt"
throughput "$G0/runs/disk" 1
stop_rad

start_rad "$G0/draft.yaml" "$G0/runs/draft"
probe_five "$G0/runs/draft"
diff -u "$G0/runs/disk/greedy.txt" "$G0/runs/draft/greedy.txt"
throughput "$G0/runs/draft" 1
throughput "$G0/runs/draft" 8
stop_rad
```

- **RAM, 25–35 min.** Capture plugin selection, load time, total host fit, expert spill, Engram placement and kernel dispatch errors from the server log. With the server live, capture peak RSS from `grep -E 'VmHWM|VmRSS' /proc/$RADPID/status` and memory availability. Greedy should be repeatable. Check 391, 9, a correct French translation, a working whitespace split/reverse/join function, and equal weight.
- **Disk and drafter, 15–25 min.** Confirm the log shows E4M3 with row scales placed on disk and the same greedy output as RAM. The DFly2 run should report actual proposals and accepted tokens. Record acceptance as accepted ÷ proposed. If disk fails, save the error and try the draft case with a copy of the RAM config and speculation set to 5, when it fits. Report that separately as a RAM-only result.
- **Independent quality comparison, 0–20 min.** Use any existing Code000 RadianceHy4Flash outputs generated from the exact five requests above, with the same template, u3, TP2, BF16 KV, greedy and drafter off. Compare generated text and finish reason. If matched outputs are unavailable and the original bf16 reference logits and harness already exist, run a matched KL check. The recorded u3 reference at TP4/4096 is mean KL 0.038375 and 94.533% top-1. A comparable KL within about 10% is the planned threshold. Report the parity gate as pending if neither reference is available.
- **G0 pass** requires a TP2 load, coherent repeatable greedies, and independent parity as above. Report disk and drafter results alongside it. If stock plus r3.1 cannot serve u3, hand the error to the PM for the Code000-engine fallback before scheduling the repeat sweep.

## Path A GPU gate · Zero damping parity (about 10 extra min)

After building Path A and preparing the isolated loop overlay in [NOTES.md](NOTES.md),
compare the same plugin at T=1 and T=2 with serial prefill. Use the same two leased cards,
drafter-off config, placement, template and requests for both runs. If the A-gate already
includes T=1, collect that baseline with the environment and probe below to save a reload.

```bash
for passes in 1 2; do
  out="$G0/runs/zero-damp-t$passes"
  start_rad "$G0/path-a.yaml" "$out" \
    RADIANCE_HOME="$LOOP_HOME:$STOCK_HOME" RADIANCE_HY4_PIPE=0 \
    RADIANCE_LOOP_PASSES="$passes" RADIANCE_LOOP_CORE=11-20 RADIANCE_LOOP_MODE=block \
    RADIANCE_LOOP_DAMP=0 RADIANCE_LOOP_ROUTE=fresh RADIANCE_LOOP_ENGRAM=anchor
  count=0
  while IFS= read -r prompt; do
    count=$((count + 1))
    probe_one "$prompt" "$out/p$count.json" 128 true
    jq -e '.choices[0].logprobs.content | type == "array" and length > 0' \
      "$out/p$count.json" >/dev/null
  done < "$G0/prompts.txt"
  stop_rad
done
for count in $(seq 1 5); do
  for passes in 1 2; do
    jq -S '.choices[0] | {message, finish_reason, tokens: .logprobs.content}' \
      "$G0/runs/zero-damp-t$passes/p$count.json" > "$G0/runs/zero-damp-t$passes/p$count.trace"
  done
  diff -u "$G0/runs/zero-damp-t1/p$count.trace" "$G0/runs/zero-damp-t2/p$count.trace"
done
```

Expect identical greedy token bytes, returned token logprobs, and finish reasons. The boundaries
at 11 and 21 already use tail-0 junctions at T=1, so pass zero uses the same operations in the
core. Zero damping restores the residual bits after the repeat. A difference flags a possible
shared-state clobber and should block the sweep. Record the first differing token or logprob.

Sources include the [r3.1 release](https://codeberg.org/keptn42/radiance-exl3-oot/releases/tag/exl3-2.4.1-r3.1) and the [upstream verification workflow](https://codeberg.org/keptn42/radiance-exl3-oot/src/tag/exl3-2.4.1-r3.1/tools/verify_oot.sh).
