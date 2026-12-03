# Reference: Code000 fork build (855f2b6b) on u3, TP2 HIP 0+2 — 2026-12-03 04:45-04:47 CT

Binary /run/media/adam-zhang/LAB/Projects/RadianceHy4Flash/build/bin/radiance (built 2026-11-30 05:13, = 855f2b6b per their
p1a-refresh run; checkout HEAD now c9e93c74), home build/radiance_home, used read-only. Config: ../code000-tp2-nospec-u3.yaml
(their measure-308 file, port changed only). ROCm 10.1 env as their run.sh. Load 26.8 s (warm page cache), 1 start, 0 crashes.
Host RSS 107.5 GiB peak, 6 GiB RAM left free while serving.

- Code000 GREEDY set (their probe.py copy, text kept; phases c1,c8,greedy as their reference; arrival5.7K corpus = git archive
  of 855f2b6b): **4 of 4 sha256 match** s2-ns-A3.json (256/256/102/64 tok). Texts: greedy-code000.md.
- prompts-g0 set (128 tok, temp 0, thinking off + reasoning_effort none, logprobs on): 5 of 5 repeatable over 2 reps and all
  correct (391; 9; "Le train arrive à midi."; working reverse_words; same weight). Texts: greedy-g0.md; tokens+logprobs: run/trace.json.
- tok/s: c1 80.1 (ref 82.1), c8 344.4 (ref 356.6) from their probe; ours 1 client 80.2, 8 clients 479.7 aggregate (128-tok requests).
Files: summary.json, greedy-*.md, run/ (raw JSON, server log), tools/ (their probe.py, patched one line to keep text; prompts.py).
