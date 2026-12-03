# Stage 2 (G0): stock Radiance 2.4.1 + keptn r3.1 does NOT serve IQR-V4 u3 — 2026-12-03

Two TP2 starts (HIP 0+2 = buses 03+09), own home .cache/g0/home (stock minus libr4d.so, plus r3.1), RADIANCE_HY4_ENGRAM_EPS=f32.
1. Runbook config (g0-ram.yaml: pin, placement expert_tiered, host pool 22500): refused in 2 s.
2. keptn-style config (g0-keptn.yaml: no pin/tiered, expert-pin-top 0.65): refused in 2 s, same errors.

Reason (both): `E startup stopped: shape this kernel does not serve`. Before it, ~84k `declare` errors, one per routed
expert of every MoE layer: `'blk.L.ffn_gate_up_exps.E.weight' takes 3 planes (trellis:codes=u3, scale=f32,
trellis=i8{65536x1}, trellis.mad=u32{2x1}, scale.col=f32[*x128]/fwht128) as one weight and no op reads it`; same for
`.scale`. Plugin claimed `hyv4flash @ (unquantised)`, model reported `quant=bf16`; 41 device + 1711 host bands
resolved to nothing. Not the known start SIGSEGV (no crash). The u3 IQR trellis gate_up (with `trellis.mad` and
fwht128 column scales) has no reading op in r3.1's hyv4flash; u3's own card names Code000's engine as required.

Not run (stop rule): stock probes, tok/s, Code000-fork reference, stages 3-4.
Logs: stage2/stock/server.try1.log(.gz), stage2/stock-keptncfg/server.try1.log(.gz) (168k lines each, mostly the repeated error).
