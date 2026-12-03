# Inkling looping and our Hy4 loop-adapter plan

inkling-research, 2026-12-03. Desk and web research only. **Fact** = stated in a cited source.
**Inference** = my reading, not stated by anyone. Pages were read through a fetch agent that summarises, so a quoted
sentence may be close to the original rather than word for word; numbers were cross-checked across two or more pages
where possible.

## Verdict (plain language)

**Inkling does not change the plan.** "Inkling" is Thinking Machines' model family. The looped one is
**Inkling 2 Mini**, released 2026-11-20. It repeats its middle 12 of 24 layers three times per token. The original
Inkling (July 2026, 975B) does not loop. Inkling 2 Mini is **looped from pretraining**: looping was switched on during
training, and the whole model, about 3T tokens of later training plus RL, learned to use it. Our design is a small
adapter on a frozen base, so Inkling's headline result (looping is ">50% more compute-efficient" than not looping)
**does not carry over as a number** to our +2-point target.

Where Inkling and our design overlap, Inkling agrees with what we already chose:

- loop a **middle** block (their ablation: the middle beat the last block on 27 of 28 evals);
- every pass **restarts from the prelude output**, with **gates that start closed**, so looping starts out as a no-op;
- a **fixed, small pass count** and **no adaptive halting**;
- a **separate KV and state cache per pass**.

Two cheap additions are worth making, and neither needs code in the trainer or plugin:

1. **Weight the held-out and probe sets in M4 toward reasoning, math and code, not knowledge recall.** Thinking
   Machines reports that knowledge benchmarks "do not improve with more passes". A knowledge-heavy test set would hide a
   real gain or show a false null. This costs about 0.25 agent-day and $0.
2. **Score T=3 as well as T=2 in M8 and M10** (local, $0, ~2-4 h of our GPU lane). In Inkling's variable-loop model,
   two passes captured only part of the gain (DeepSWE 28 at two passes against 47 at three). This is evidence from a
   pretrained loop, not from an adapter. We already train T in {2,3}, so scoring T=3 costs only evaluation time.

Nothing in the research suggests that +2 points at T=2 is unrealistic for a frozen-base adapter:

- alesha's adapter self-reports much more (+8 to +18).
- A 2026 retrofit paper found a frozen-base rank-16 LoRA adapter **matched** a fully trained looped block (83.8% against
  84.0%). It was a 0.5B model on synthetic tasks, so this is weak evidence for Hy4.

The research does name known failure modes, and the plan already guards against most of them:

- gains go to reasoning, not knowledge (addition 1 above);
- general ability can drop at T>1 (our BetterBench check at T=2 covers this);
- quality falls off beyond the trained pass count (serve only T ≤ 3);
- learned halting failed in the one adapter study that tried it.

## Inkling 2 Mini: how its looping works (facts, with sources)

| Item | Inkling 2 Mini | Source |
|---|---|---|
| What | Thinking Machines' first looped release, 2026-11-20; 26.4B MoE, 3.4B active (5.4B "effective active" at 3 passes); 128 experts, top-8; Apache 2.0 | [blog], [HF], [vllm] |
| Layers that loop | 24 layers: prelude 0-5, **core 6-17 (the middle 50%)**, coda 18-23; config `loop_config: {core_start: 6, core_end: 18, num_passes: 3, gate_rank: 64, is_varloop: false}` | [vllm], [config] |
| Passes | **Fixed at 3**; no halting or early exit. A separate research checkpoint (TML-d24-varloop) takes 1-5 passes, chosen at inference | [blog], [vllm], [varloop] |
| Pass input | "Every pass starts from the prelude's output." Pass p+1 sees pass p only through **messages** | [blog], [vllm] |
| Mixing and gating | Each core sublayer input (attention Q, K and V inputs and the MLP input, read separately) gets its own message, read from the previous pass's blocks by an attention-residual read with a learned query. Gate: `h = W_down·[rms(input), rms(message)]`, `out = (1 − tanh(W_forget·h))·input + tanh(W_gain·h)·message`, rank 64. The gate "initially blocks the entire message", so each loop starts as in a non-looped model | [vllm], [blog] |
| Pretrained in or added later | **Pretrained in.** Looping was "introduced during training in a stable manner" on the mainline scaling ladder. Then expert pruning (384→128), 1T tokens distilled from a larger Inkling, SFT, RL (2.2T tokens, 2,000 steps), and on-policy distillation. No frozen-base or adapter variant exists | [blog] |
| Training objective | Their mainline recipe (pretraining LM loss, distillation, RL); no loop-specific loss is described | [blog] |
| Pass-count training | Varloop model: passes sampled **1:2:6:2:1** over 1-5 in midtraining, then post-trained at 3 | [varloop] |
| KV cache | **Per pass**: "24 layers but 48 KV caches and 48 conv-state caches". A shared-KV override saves little (KV capacity 175K → 194K tokens) | [vllm] |
| Inference cost | One GB200, batch 1 decode: 1 pass 1.51 ms, 2 passes 2.67 ms, 3 passes 3.85 ms (×2.55). KV capacity 352K → 175K tokens | [vllm] |
| Block-choice ablation | "looping the middle 12 layers resulted in larger gains ... than looping the last 12 on 27 out of 28 evaluations"; compute-equivalent gain 1.51-1.91× (middle) against 1.24-1.36× (last) | [blog] |
| Looped vs not | A non-looped model of equal size needs ">1.5×" the compute to match held-out loss; the looped model costs 7.5% more to train | [blog] |
| Gains by pass count (varloop) | DeepSWE v1.1: 0.7 / 28.3 / 47.4 / 46.9 / 48.2 at 1-5 passes; SWE-Bench Pro v2 Hard: 39.7 / 69.1 / 78.9 / 76.0 / 78.4 (mapping of values to pass counts taken from chart order). Knowledge evals (SimpleQA Verified, AA-Omniscience and others) "don't improve with more passes"; N-hop lookup keeps improving out to 10 loops | [blog] |
| Headline benchmarks (3 passes, vendor-reported, no non-looped control) | DeepSWE 48.2, SWE-Bench Verified 79.2, Terminal Bench 2.1 71.6, GPQA Diamond 86.6, HLE-Diamond 15.2, Vals Index 46.5 | [blog], [HF] |

Not stated anywhere: whether router choices are recomputed per pass (inference: they must be, since each pass routes
a different hidden state), per-pass embeddings, the step at which looping was switched on, or the pretraining token
count.

**Other "Inkling" candidates.** The original Inkling (2026-07-15; 975B total, 41B active; 66 layers) has no loop keys
in its config and is not looped ([raschka], [config-orig]). The HF card calls Inkling 2 Mini "the first looped
transformer we have released". No other model, paper or company named Inkling with a looping technique turned up.
**Most likely meaning: Inkling 2 Mini.**

## Comparison and recommendations

Cost columns: agent-days (*est.*) and dollars; "M#" is the milestone in `plan.md`.

| # | Point | Inkling 2 Mini | Ours (Hy4) | Adopt? | Evidence and reasoning | Cost |
|---|---|---|---|---|---|---|
| 1 | Base | Whole model trained with looping (pretrain + RL) | Frozen base + 70M-class adapter; T=1 bit-exact | **No** (cannot) | Fact: Inkling has no adapter variant. Retrofitting looping fully (McLeish et al.) used ~50B tokens and full training at 1B scale; we have ~15M tokens and $350 | - |
| 2 | Which block loops | Middle 50% (6-17 of 24), chosen by ablation against the last 12 | Layers 11-20 of 42 (24% of depth, at 26-50%), chosen to keep Engram at the entry and avoid the drafter | **No change now; widen the block as the first M8 retry knob** | Fact: middle beats last (27/28). Inference: our block is the right region but a smaller share of depth than Inkling (50%), alesha (33%) or DS4.1 (30%), so each pass adds less depth. Widening to 11-24 or beyond puts Engram layer 21 inside the core and needs the `pass0`/`every` rule on both sides. M2's untrained sweep cannot rank blocks for a *trained* adapter (Inkling's ablation was trained) | If used as the M8 retry: +1-2 agent-days (Engram rule, trainer + plugin), ~+20-40% step cost ($10-40) *est.* |
| 3 | Pass input | Every pass restarts from prelude output; previous pass only through messages | Entry gate: `anchor + tanh(g_s)·(s_prev − anchor) + mix`, starting at anchor | **No** | Same idea at init (both start from the prelude output). Ours can also learn to carry `s_prev`, which is a superset | - |
| 4 | Gating and mixing | Per sublayer input (Q, K, V, MLP), rank-64 forget/gain gate, attention-residual read over the previous pass's blocks; starts closed | One mixer per core layer, additive `x + dκ·x + γ·B·A·norm(m_prev)`, rank 128, plus rank-16 per-pass LoRAs; gates start at 0 | **No** (possible later experiment) | Same principle (closed-start gate, previous-pass message). Inkling's design is per sublayer and finer-grained, but no evidence shows it is better *as an adapter*, and switching breaks alesha's v3 format, Jason's trainer and our plugin contract | If ever tried: 3-5 agent-days (trainer + plugin + contract) + a rental ($30-50) |
| 5 | Pass count | Fixed 3; varloop trained on 1-5 (peak at 3) | Train T~{2,3}; quality bar measured at T=2 | **Yes: also score T=3** in M8/M10 | Fact (pretrained loop): 2 passes captured roughly half of the 3-pass gain on DeepSWE; gains flatten after 3. Inference: a frozen adapter may behave differently, but we train T=3 already, so evaluation is the only cost. M6's pre-flight already checks that T=3 runs | ~0.25 agent-day; ~2-4 h local GPU; $0 |
| 6 | Adaptive halting | None | None | **No** | Fact: Inkling ships fixed passes. Retrofit paper (2608.11233): its learned halting head failed (9.11%). alesha's stop-KL is end-of-answer matching, not halting | - |
| 7 | Objective | LM pretraining, distillation from a larger Inkling, RL | CE on response + 0.2·KL to the T=1 teacher (top-128) + stop-KL 0.15; 25% retention bins KL-only; optional GSPO RLVR (M9) | **No** | Inkling's objective is a full-model recipe and does not transfer. Supporting facts: distillation and RL both appear in Inkling's pipeline, and McLeish's "healing" on low-shift data before task data matches our self-generated Hy4 answers. The trainer.md objective is CE+KL, not pure KL (see ASK) | - |
| 8 | KV cache | Per-pass KV and conv state; shared-KV option saves little | Per-pass state (as in alesha's QFN plugin) | **No change; budget memory in M7** | Fact: per-pass caches cost Inkling about half its KV capacity at 3 passes. Inference: on TP2 with ~6 GiB host RAM free (plan risk table), M7 should size per-pass KV for T=3 before the long-context tests | Inside M7's existing measurement; $0 |
| 9 | Test set | Gains on agentic coding, reasoning, n-hop; none on knowledge recall | M4 held-out set: math, code, science, chat (mix not yet fixed) | **Yes: weight toward reasoning, math and code; keep knowledge items out of the primary metric** | Fact: knowledge evals do not move with passes (Inkling); training-free loops gain mostly on knowledge multiple choice (2605.23872), which is a different, untrained effect. Our bar is one paired number, so the set's mix decides what it can see | ~0.25 agent-day in M4; $0 |
| 10 | Behaviour at T=1 | Varloop model collapses at 1 pass (DeepSWE 0.7) | T=1 bit-exact to stock by construction | **No** (ours is better here) | Confirms the frozen-base choice: a bad adapter costs nothing at T=1 | - |
| 11 | Pass extrapolation | Works to 5 (varloop, trained there) | Trained {2,3} | **No; serve only T ≤ 3** | Facts: McLeish's accuracy plateaus beyond the trained depth; 2608.11233 falls from 91% at depth 14 to 11% at 22 beyond its trained range | - |

## Is +2 points at T=2 realistic? Known failure modes

**Facts:**

- **Frozen-base adapters can produce gains.**
  - alesha's frozen-base adapter on Qwen3.8-Flash-Next self-reports pooled think suites 68.3 → 86.7 at T=2 and LCB v6
    77.7 → 85.7 (`context/SURVEY.md`).
  - Jason Titus's DS4.1 adapter: LCB v6 +9 at T=2.
  - Shapiro (2608.11233): a frozen-base rank-16 LoRA plus bridge matched a fully trained 12-layer looped block (83.8%
    against 84.0%, p = 0.81) on Qwen2.5-0.5B. Its tasks are synthetic rule-following tasks.
- **Fully trained loops do better** (McLeish 2511.07384, ~50B tokens): GSM8K +12 to +18 over the same model
  post-trained on the same data. Inkling is pretrained in. Neither tells us what 15M tokens on a frozen 42-layer MoE
  can do.
- **Known failure modes:**
  - gains appear on math and reasoning but not knowledge (Inkling; McLeish);
  - math-only retrofit training slightly lowers HellaSwag, ARC and OBQA (McLeish);
  - catastrophic interference when the adapter learns a second task (2608.11233);
  - collapse beyond the trained depth (both papers);
  - block repeats thrash MoE routing when untrained (2605.23872; already in our risks as R3).

**Inference:**

- **+2 points is a modest target relative to the adapters reported so far.** The risk is that the gain fails to
  appear on Hy4 at all, not that the target is too high. Hy4 differs from those bases in its Engram layers and its
  hidden size, and our core is a smaller share of depth. The plan's one retry after a flat M8 should, in my view,
  widen the core first (row 2), since that is the lever Inkling's ablation says matters, before changing the learning
  rate.
- **The BetterBench check should run at T=2 (and T=3), not only at T=1.** T=1 is exact by construction, so it cannot
  regress, and McLeish's general-ability losses would show only at T>1.

## Sources

- [blog] Thinking Machines, "Introducing Inkling 2 Mini", 2026-11-20: https://thinkingmachines.ai/news/inkling-2-mini/
- [card] Inkling 2 Mini model card: https://thinkingmachines.ai/model-card/inkling-2-mini/
- [varloop] TML-d24-varloop-research model card: https://thinkingmachines.ai/model-card/tml-d24-varloop-research/
- [HF] https://huggingface.co/thinkingmachines/Inkling-2-Mini
- [config] https://huggingface.co/thinkingmachines/Inkling-2-Mini/resolve/main/config.json
- [config-orig] https://huggingface.co/thinkingmachines/Inkling/resolve/main/config.json
- [vllm] vLLM blog, "Inkling 2 Mini on vLLM: Day-0 Support for a Looped Model": https://vllm.ai/blog/2026-11-20-inkling2-mini
- vLLM recipe: https://recipes.vllm.ai/thinkingmachines/Inkling-2-Mini
- [raschka] https://www.sebastianraschka.com/blog/2026/inkling-architecture-benchmark-notes.html (original Inkling; no looping)
- Kaitchup (paywalled; KV numbers only): https://kaitchup.substack.com/p/inkling-2-mini-vs-qwen36-35b-a3b-vs-gemma-4-26b-a4b
- Original Inkling release: https://axios.com/2026/07/15/mira-murati-thinking-machines-open-weight-model-inkling
- McLeish et al., Retrofitted Recurrence, arXiv 2511.07384: https://arxiv.org/abs/2511.07384
- Shapiro, Retrofitting Recurrent Depth, arXiv 2608.11233: https://arxiv.org/abs/2608.11233
- Training-Free Looped Transformers, arXiv 2605.23872: https://arxiv.org/abs/2605.23872
- Attention residuals (cited by Inkling, not read): arXiv 2603.15031
- Our design: `plan.md`; `plan/hy4-serve-g0/brief-common.md`; `plan/archive/hy4-loop-build/out/inputs/{REPORT.md,trainer.md}`; `context/{SURVEY.md,FEASIBILITY.md}`

```
STATUS: done — Inkling = Thinking Machines' Inkling 2 Mini (looped, 2026-11-20); it does not change the plan
RESULT: Pretrained-in loop (middle 12 of 24, fixed 3 passes, closed-start gates, per-pass KV); it confirms our choices
        of a middle block, closed-start gates, prelude re-entry, no halting and per-pass caches. Its >1.5× efficiency does not transfer to frozen adapters.
        Adopt (both $0): M4 test set weighted to reasoning/math/code (knowledge does not move with passes); score T=3 too in M8/M10 (~2-4 h local).
        No: halting, Inkling's gate shape, objective change. Keep "widen core" as the first M8 retry (+1-2 agent-days, Engram rule).
        +2 pts at T=2 looks modest vs alesha's (+8 to +18) and a frozen LoRA-16 that matched a full block (2608.11233, 0.5B, synthetic).
FILES: plan/hy4-serve-g0/out/inkling/REPORT.md
DIFF: none
ASK: The task text calls our objective "KL distillation"; trainer.md says CE on response + 0.2·KL + stop-KL (KL-only in 25% retention bins). Confirm which we use. Also: run BetterBench at T=2/T=3, not just T=1?
```
