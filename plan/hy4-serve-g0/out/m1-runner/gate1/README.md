# Gate 1 GPU run: Hy4 loop port de153052 on c9e93c74, u3 TP2 HIP 0+2 (2026-12-03 06:37-06:51 CT)

**Gate 1: (a) PASS, (b) PASS.**
- (a) Loop off reproduces c9e93c74 stock. Stock (this build) and plain T=1 each match the smoke-c9e93c74 baseline at
  4/4 greedy sha256 and 5/5 G0 traces (text, tokens, logprob bits, finish, count).
- (b) Controls T=1 (RADIANCE_LOOP_GRAPH=1) vs T=2 λ=0 is bit-identical: 4/4 greedy, 5/5 traces. The plugin's loop line
  `Hy4 loop: layers 11-20, 2 passes, block, damping 0, route fresh, Engram anchor` is declared; see "Loop line".

Build: `engine/.worktrees/c9e9/build` at HEAD de153052; `ninja -j32` under the lock reported "no work to do".
Runbook: out/m1-porter/gpu-check.md, with RECHECK fixes R1 (failures recorded in `failed`, lane carried on, mixed
last), R2 (mixed + resume also on controls), R3 (teacher-forced re-feed), R5 (pause ≥81°C, resume ≤75°C), and one
start retry. Driver: scripts/gate1.sh; score: scripts/verdict.py → verdict.txt.
20 server starts in all (12 cases + 8 notes-pass): every one READY on try 1, 0 SIGSEGV, every server
stopped. Drives peaked at 60°C (SERVE). Lock held for the lane (06:37-06:47) and the notes pass (06:47-06:51).

## Loop line (the runbook's grep failed and the evidence is in /graph)
`rad_note` output goes to the program's notes, which are served at `/graph` (and `--debug-graph`). It is not in the
server log at the default level: even the plugin's own `Hy4-flash (hyv4flash): …` note never appears there. So all 8
`*:loopline` entries in `failed` come from the grep, not from the loop. The notes pass (scripts/notes.sh,
notes/<case>/loopnote.txt) restarted each config and read `/graph`:
t1-controls: no loop note; t2-zero/t2-half/t2-one/t3-half/variant-layer/variant-reuse/variant-every each give the
expected `Hy4 loop: layers 11-20, <T> passes, <mode>, damping <λ>, route <r>, Engram <e>`.
Runbook fix: grep the /graph notes instead of server.log (R6 also asks for a controls-mode note).

## Other results
| Check | Result |
|---|---|
| Graph controls vs stock (informational) | 4/4 greedy, 0/5 traces: the controls change logprob bits, not the greedy text |
| Determinism (5 G0 prompts ×2, bits) | t2-half identical, t2-one identical, t3-half identical |
| λ>0 changes output vs λ=0 | t2-half/t2-one/t3-half: logprobs differ on 5/5, text on 3/5; answers still correct (391, 9, French, …) |
| R3 re-feed (P+G[:k], n_predict 1, prefix cache reset) | controls 46/47 (miss: greedy-2 k=64), t2-half 48/48 → within one miss: yes |
| R2 resume (5,386-tok prompt twice, sequential) | both controls and t2-half: cache hit 5,376 tok, output NOT bit-identical → an engine property, not the loop |
| R2 mixed batch | controls: texts same, logprob bits differ (6 vs 1 mixed steps); t2-half: streaming text diverges at char 55 on a near-tie whitespace token (5 vs 1 mixed steps). Controls fail too, so not attributable to the loop |
| Variants (layer, reuse, Engram every) | 2/2 requests each, coherent, no error/hang/crash |
| Synthetic adapter parse | not run here (CPU item; porter's cpu-ctest-r2) |

tok/s, one client (probe c1 256 tok | ours 128 tok): stock 69.8 | 70.2; plain T=1 70.2; controls T=1 69.2 | 69.4;
T=2 λ=0 56.4 | 56.4; T=2 λ=0.5 — | 56.6; T=3 λ=0.5 — | 48.2. T=2 costs ~19% and T=3 ~31% at one client.
Peak host RSS (VmHWM): 107.1-108.1 GiB in every case (stock 107.6, T=2 λ=0.5 108.1); ~6 GiB RAM free while serving.
Card VRAM used ≤32,507 MiB (of 32,624) on both cards in every case.

Files: verdict.txt, failed, gate1.log, notes.log, <case>/ (server.log(.gz), code000-probe.json, p*-*.json,
trace.json, greedy.txt, throughput-1.json, resume*.json, refeed.json, mixed-*.json, memory.txt, steps.log),
notes/<case>/ (loopnote.txt, graph.json.gz), scripts/.
