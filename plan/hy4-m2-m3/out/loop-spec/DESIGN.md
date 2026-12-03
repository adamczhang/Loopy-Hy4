# Speculative decoding with the Hy4 loop on (loop-spec, 2026-12-03)

**Result:** the loop can serve speculation with no edit to stock Radiance and no new hook point.
- The refusal at `hyv4flash.cpp` `declare` (port `8452620`, PORT.md F-S1) was a guard, not a missing mechanism.
- Every piece of state the loop adds is rolled back by the mechanism that already rolls back the real layers.
- DFly2 reads nothing inside the core.

The change is 4 hunks in `hyv4flash.cpp` on branch `hy4-loop/spec` (worktree `keptn/.worktrees/spec`, off `8452620`); see `PORT.md`.

## 1. How speculation works for Hy4 on stock 2.4.1 + keptn r3.2

### Drafters

| Drafter | What it is | Served when |
|---|---|---|
| **DFly2** | The container's block drafter: 5 layers, `RAD_DRAFT_BLOCK`, block = depth + 1 = 6 rows, greedy proposals. keptn's tuned m350 run (`base.yaml`, `num-speculative-tokens: 5`) logs `'dfly2' proposes 5 token(s) in ONE block pass over 6 row(s)`. | `max_spec > 0` and the container has DFly2 weights |
| **Prompt lookup** (ngram) | Core-side: no weights, no draft pass. It fills in for any sequence DFly2 declines. Alone with `--spec-ngram K` (or `RADIANCE_HY4_DFLY=0`). A proposal is verified only when its record says it pays at the measured step cost. | `max_spec > 0` |
| Suffix | Core-side, a selector on a *serial* head's chain (`--draft-suffix`). It does not apply to a block drafter. | Not for Hy4 |
| MTP | Hy4 ships no MTP head, and the plugin declares none. | Not available |

- **Tree verify:** not used. Hy4 is a chain (`spec_parent` is null; the plugin never reads it).
- **Coupled drafts:** `--draft-coupling`; the default is off.

### What DFly2 reads from the target

All of it lies outside core 11-20. m350's config is `dfly_target_kv_layers = dfly_target_index_layer = 25 29 33 37 41`.

- **`final_hidden` at the anchor row:** the trunk's last row after the final norm. It is a PERSIST plane while DFly2 is served.
- **The latent KV cache of trunk layers Lkv = 25, 29, 33, 37, 41.** The query pass also writes its own 6 rows there, past the committed end. Every row is written before any row reads it.
- **The selection snapshot of trunk layers Lidx (the same five):** `dfly.sel_snap` and `dfly.nsel_snap`. These are copied right after each layer's `qsa_select`, keyed by real layer index.
- **Writes nothing else:** no indexer key, no tail row, no Engram history (`hyv4flash_dfly.h` header, "Rollback").

### The verify graph

A verify is an ordinary trunk step (`draft_pass == 0`, phase DECODE).
- Each drafting sequence carries 1 + `n_spec` rows: the bonus token and 5 drafts, at consecutive positions.
- Every row is sampled (`n_out == T`, so the head reads `final_hidden` directly, P-08).
- The recording key adds only `select`, `nonabs` and the head choice (`pass_key`).
- The step runs the same `step()` as a decode. Only T and the positions differ.

### How rejected tokens are rolled back

Nothing is undone explicitly. The core advances `seqused` by the accepted count, and the next step carries the first unaccepted position again.

| State | Kind | How a rejected row disappears |
|---|---|---|
| Latent KV, sliding and sparse | Paged, addressed by position | Not visible past `seqused`; the next step rewrites the slot before reading it |
| Indexer pooled keys | Paged, one page per 4 positions | A group closed by speculative rows is pooled again when it really closes. The scorer reads only groups under the context. |
| Indexer raw-key tail | Linear state, a ring of `ratio + max_spec` rows by position | The ring is long enough that rows still needed for an open group survive 5 rejected rows. A rejected row is rewritten (`RADIANCE_HY4_TEST_RING` is keptn's gate that this fails if shortened). |
| Engram token history | CONV state, one window shared by the 4 Engram layers | `engram_ids` reads the window where the last verify left it, through `num_accepted` |
| DFly2 draft rows in Lkv | Paged | As latent KV; written before read |
| Selection snapshots | PERSIST plane per Lidx | Rewritten (or cleared) every trunk step before the next query pass |

## 2. The loop under speculation

### What the loop adds per step (from `declare_loop`)

1. **Virtual layers** `64 + 32·(p−1) + (l − 11)`, one per repeat pass and core layer.
   - They are bound to the **same** KV groups as the real layer: latent; for sparse layers 13 and 17 also the index and tail groups.
   - So they share the same block tables, slot mapping, `seqused` and state slots.
   - The Engram CONV history is **not** bound to them: the Engram runs on pass 0 only, and `every` replays saved values.
2. **Per-step scratch:**
   - `loop.pass_input` (λ<1);
   - `loop.route.<l>.ids/weights` (`ROUTE=reuse`);
   - `loop.eg.<l>.key/value/mask` (`ENGRAM=every`).
   - All of these are PERSIST only so that the planner keeps them alive across the repeat window. Each is written on pass 0 (or at the save) and read on later passes **of the same step**.

### Verify rows through T passes

Each verify row goes through layers 0-10, then the core T times, then 21-41, like any row.
- On pass p, the virtual layer's attention writes the step's rows into the virtual cache at the rows' slots before reading.
- It reads the committed rows of pass p from earlier steps, causally, within the verify block. This is exactly what a 1-row decode of the same token would see.
- **Rollback is the stock mechanism, unchanged:** a rejected row's virtual latent, index and tail entries sit at the same position-addressed slots as the real layer's. They are invisible past `seqused` and rewritten by the step that carries that position again.
- The tail ring of a virtual sparse layer is sized by the same group: `ratio + max_spec`.
- The per-step scratch never crosses a step, so a rejected row's scratch never reaches the next step. `loop_spec_test` checks that every `loop.*` buffer's first use in a step is a pure write.

### What the drafter consumes when the loop is on

- **`final_hidden`:** the **final looped** hidden state, i.e. after T passes, λ blending, layers 21-41 and the norm. It is the trunk the drafter is drafting for.
- **The caches and selections of layers 25-41,** which these layers computed from the looped stream. Those layers run once per step, so each snapshot is taken once.
- **It touches no virtual layer.** `loop_spec_test` checks this, and that DFly2's passes issue exactly the controls' ops.
- **Guard:** if a future `RADIANCE_LOOP_CORE` reached a DFly2 target layer, the core would revisit that layer's snapshot and cache every pass.
  - So declare **declines DFly2** (it does not refuse the program). The core falls back to prompt lookup, as stock does for any declined drafter.
  - The reason is printed: `a DFly2 target layer lies inside the Hy4 loop core`.
  - Core 11-20 is far from 25.

### Exactness claims

| Claim | Why | Checked by |
|---|---|---|
| Loop off with speculation is the pristine plugin, bit for bit | The spec hunks restore stock text for the `dfly` flag and the probe. The new target check runs only when `graph_on()`. | CPU `hy4_loop_spec_off_matches_stock` (TP1/2/4, graph and traces of decode, verify, mixed, DFly2 passes). GPU (A) stock-spec → off-spec and t1-spec. |
| Controls T=1 with speculation = stock with speculation | Gate 1 showed that controls = stock on GPU without speculation. Speculation adds only the drafter, whose passes issue the stock ops, and the verify T. | CPU (op sequence). GPU (A) stock-spec → t1-controls-spec. |
| T=2 λ=0 with speculation = controls with speculation | λ=0 restores the pass input bits (`loop_lerp`). The drafter's handles are shared because `declare_loop` is appended after the drafter, so its inputs are bit-identical. | CPU (trimmed graph hash, draft-pass hash). GPU (A) t1-controls-spec → t2-zero-spec. |
| Greedy spec-on = spec-off at T=2 and T=3 | Mathematically yes (exact verify, causal rows). In bits, it holds only as well as stock's own spec-on vs spec-off: a 6-row verify can pick other kernel bands than a 1-row decode. | GPU (B), prompt by prompt on 8 short + 2 long prompts: any prompt where spec-on and spec-off differ must first differ at a near tie (logprob gap between the two disputed tokens no larger than stock's own spec-on/off flips, floor 0.05, cap 0.5 nats); refeed misses must be near ties and within one of controls'; determinism ×2. |
| Rollback of the loop's state | Same addressing as the real layer (above). | CPU (addressing only): virtual vs real cache-op signatures on verify steps at T=2 and T=3; the Engram history advanced as with controls. GPU (the executed test): the **sabotage** run (`RADIANCE_HY4_DFLY_SABOTAGE=1`, nearly every draft rejected) compared with the loop's spec run as a stock sabotage run compares with stock spec (same 6-row verify shape on both sides), plus refeed short and long. |

### Still refused or declined with the loop (`graph_on()`)

| Setting | Outcome | Why |
|---|---|---|
| KV streaming (`kv_resident_blocks > 0`) | Refused, as before | Ring-bound resolve and the stager were never tested with repeats |
| i8 KV (`--kv-cache-dtype i8`) | **Refused (new)** | The loop is untested with r3.2's X-07 i8 latent KV. Before this branch it was only a rule in the brief. |
| `--draft-coupling on` | **Refused (new)** | Coupled proposals are not covered by the GPU check |
| DFly2 target inside the core | Declined; prompt lookup | See above. The probe still offers `draft_depth 5` (fixed) in this case, so prompt lookup runs at depth 5; that is fine (review N2). The decline is logged once (the first target found). |
| `--spec-ngram` without `RADIANCE_HY4_DFLY=0` | Engine refuses to start | Stock r3.2 behaviour, not the loop's: keptn's plugin never reads `draft_head_off`, so DFly2 is still declared and stock refuses `--spec-ngram` beside a draft head. Prompt lookup alone needs `RADIANCE_HY4_DFLY=0` (review B1). |

**Tree verify:** Hy4 has no tree drafter, so nothing to refuse.

## 3. Expected acceptance with a looped (and later trained) target

DFly2 was trained against the T=1 model: its fusion reads T=1 `final_hidden`, and its attention reads T=1 latents of layers 25-41. Expected effects:

| Setup | Expected acceptance and speed |
|---|---|
| **Controls T=1, T=2 λ=0** | Identical to stock: same tokens, same acceptance |
| **T=2/T=3, λ=0.5, untrained** | The looped trunk stays close to T=1 (Gate 1: R3 refeed 40/40 at T=2; coherent variants). Expect a **small drop**, a few points: the drafter sees slightly shifted hidden states and latents, and the target's argmax moves where the loop changes it. |
| **Speed (upper bounds)** | If acceptance held, tok/s would scale like the spec-off loop cost: at most about 107 × 54.7/69.4 ≈ **84 tok/s at T=2** and about 107 × 47.2/69.4 ≈ **73 at T=3**. These are upper bounds: acceptance will drop somewhat, and a verify's 6 rows pay the core T times. The real numbers come from the GPU check. |
| **Trained adapter** | The adapter exists to move the core's output away from T=1. The further it moves the target's distribution and the layer-25-41 states, the lower the acceptance. The loss is concentrated where the loop "helps" (reasoning, math, code). Outputs stay exact (verify), but speed drops. |

Mitigations if the drop costs too much speed:
1. **Distill DFly2 on the looped target:** a short fine-tune of the drafter on `final_hidden` and latents from the m350 + adapter engine. The training stack already collects engine data. This is the standard fix.
2. Use `--draft-window adaptive` or `--draft-min-accept` so low-acceptance sequences stop drafting.
3. Fall back to prompt lookup (`--spec-ngram 5`), which does not depend on hidden states. It helps on code and repetitive text only.

The GPU check measures acceptance per setup (`radiance:draft_accepted_total / draft_tokens_total`), so the pilot can track it.

## 4. What is not covered on CPU

- Numerics: kernel bands for 6-row verify versus 1-row decode are GPU-only.
- The core's scheduler and its acceptance bookkeeping: they are stock, and exercised only by the GPU check.
- A real m350-sized ring and window: the CPU fixture uses window 16, ratio 4 and `max_spec` 5.
- **Rollback itself.** The CPU tests are addressing tests (rollback by construction): every virtual layer's cache
  operations equal its real layer's on decode, verify and mixed steps, and the Engram history is advanced exactly as
  with the controls (once a step). No CPU test steps a verify, applies an acceptance count and steps again; the fakes
  do not model the block manager. The executed rollback test is the GPU check: the rejection storms (stock and loop)
  and refeed on 8 short and 2 long (~6-7K-token) prompts. The long prompts are what reach the sliding-window wrap
  (512) and sparse selection past the dense limit (2048), with rejected verify rows in both.
