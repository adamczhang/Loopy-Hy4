#!/usr/bin/env python3
"""Arithmetic behind trainer-scout's estimates (ESTIMATES, not measurements).
Shapes from tencent/Hy4-flash config.json text_config (read 2026-12-02). Run: python3 calc.py"""
M = 1e6; G = 1e9
H, V = 3072, 120832
QA, KVL, ROPE = 1024, 512, 64
NOPE, VD = 192, 256          # qk_nope_head_dim, v_head_dim
E_ROUT = 3 * 1536 * 1536     # one routed expert (latent 1536, intermediate 1536) = 7.08M
TOPK, NE = 16, 512

def attn(heads, sparse):
    q_a = H * QA
    q_b = QA * heads * (NOPE + ROPE)
    kv_a = H * (KVL + ROPE)
    kv_b = KVL * heads * (NOPE + VD)
    o = heads * VD * H
    gate = H * heads * VD            # elementwise value gate (gated MLA)
    idx = (QA * 16 * 128 + H * 128 + H * 16) if sparse else 0   # indexer, rough
    return dict(q_a=q_a, q_b=q_b, kv_a=kv_a, kv_b=kv_b, o_proj=o, gate=gate, indexer=idx)

def ffn():
    return dict(router=H * NE, shared=3 * H * 1536, latent_in=H * 1536, latent_out=1536 * H)

def layer_active(sparse):
    a = attn(32 if sparse else 64, sparse); f = ffn()
    return sum(a.values()) + sum(f.values()) + TOPK * E_ROUT, sum(a.values()) + sum(f.values())

types = ['D', 'D'] + (['S', 'S', 'S', 'D'] * 10)   # 0,1 sparse(DSA); then 3 sliding + 1 sparse
assert len(types) == 42 and types.count('D') == 12
act = [layer_active(t == 'D')[0] for t in types]
act[0] = layer_active(True)[1] - sum(ffn().values()) + 3 * H * 13824   # layer 0 dense FFN
nonrout = sum(layer_active(t == 'D')[1] for t in types[1:])
print(f"per-layer active: sliding {layer_active(False)[0]/M:.0f}M, sparse {layer_active(True)[0]/M:.0f}M")
print(f"total active (no Engram) ~{(sum(act) + 2*H*V)/G:.1f}B (incl. embed+head {2*H*V/G:.2f}B); "
      f"non-routed total {nonrout/G:.2f}B; routed total {41*NE*E_ROUT/G:.1f}B")

CORE, CODA_START = range(14, 26), 26
P_pre = sum(act[0:14]); P_core = sum(act[14:26]); P_coda = sum(act[26:42]); P_head = H * V
print(f"prelude 0-13 {P_pre/G:.2f}B, core 14-25 {P_core/G:.2f}B, coda 26-41 {P_coda/G:.2f}B, head {P_head/G:.2f}B active")

# FLOPs per trained token (2 FLOP per MAC). Frozen base: backward needs dX only (2x), not dW.
# Per-layer activation checkpointing adds one recompute forward (2x). Grad segments: 2+2+2 = 6.
def flops_tok(T, ckpt=True):
    g = 6 if ckpt else 4
    f = 2 * P_core                     # pass 0, no grad (frozen stem)
    f += 2 * (P_coda + P_head)         # online teacher: s_0 through frozen coda + head
    f += (T - 1) * g * P_core          # extra passes with grad
    f += g * (P_coda + P_head)         # student coda + head with grad
    return f * 1.06                    # +6% attention score/value FLOPs at 2k context (see hy4-pytorch.md)
f2, f3 = flops_tok(2), flops_tok(3); favg = (f2 + f3) / 2
print(f"FLOPs/token: T=2 {f2/G:.1f} G, T=3 {f3/G:.1f} G, mix(2,3) {favg/G:.1f} G")

# Adapter size (alesha recipe ported): entry rank 128 on 2x stream, mixers rank 128 on every core layer,
# rank-16 LoRA on core (12) + coda (8) layers; router LoRA rank 8.
S = 4 * H
entry = 128 * 2 * S + S * 128
mixer = 128 * S + S * 128
def lora(i, o, r=16): return r * (i + o)
def layer_lora(sparse):
    h = 32 if sparse else 64
    return (lora(H, QA) + lora(QA, h * (NOPE + ROPE)) + lora(H, KVL + ROPE) + lora(h * VD, H) + lora(H, h * VD)
            + lora(H, 1536) * 2 + lora(1536, H) + lora(H, 1536) + lora(1536, H) + lora(H, NE, 8))
core_l = sum(layer_lora(types[i] == 'D') for i in CORE)
coda_l = sum(layer_lora(types[i] == 'D') for i in range(26, 34))
adapter = entry + 12 * mixer + core_l + coda_l
print(f"adapter ~{adapter/M:.0f}M params (entry {entry/M:.1f}M, 12 mixers {12*mixer/M:.1f}M, "
      f"core LoRA {core_l/M:.1f}M, coda LoRA {coda_l/M:.1f}M) = {adapter*4/2**20:.0f} MiB fp32")

# Step time: tokens per optimizer step x FLOPs/token / achieved FLOP/s.
H200_PEAK = 989e12   # bf16 dense, NVIDIA H200 spec (FP8-stored experts are dequantized to bf16 tiles)
for tok_step, label in ((49152, "Jason default 24,576 x 2"), (32768, "pilot 8,192 x 4")):
    for mfu in (0.033, 0.10, 0.25):
        s = tok_step * favg / (H200_PEAK * mfu)
        print(f"  {label}: MFU {mfu:.1%} -> {s:5.0f} s/step; 1,200 steps = {1200*s/3600:5.1f} h; 100 steps = {100*s/60:4.0f} min")

# QFN calibration: run_option2_continual_merge, 24 steps x 2 x 8,192 tok in ~14 min on 2x RTX PRO 6000 (pipeline).
qfn_layer = 100e6; qfn_core = 16 * qfn_layer; qfn_coda = 16 * qfn_layer; qfn_head = 2560 * 248320
qf = lambda T: 2*qfn_core + 2*(qfn_coda+qfn_head) + (T-1)*6*qfn_core + 6*(qfn_coda+qfn_head)
qfa = (qf(2) + qf(3)) / 2
tps = 24 * 2 * 8192 / (14 * 60)
print(f"QFN calib: {qfa/G:.1f} GFLOP/tok x {tps:.0f} tok/s = {qfa*tps/1e12:.1f} TFLOP/s achieved "
      f"(~{qfa*tps/500e12:.1%} of an assumed 500 TF bf16 dense RTX PRO 6000; a lower bound, wall time incl. evals)")

# Memory on one card, core 14-41 resident, prelude cached, Engram lookups precomputed.
rout_fp8 = 28 * NE * E_ROUT * 1.0 / G
nonr = sum(layer_active(types[i] == 'D')[1] for i in range(14, 42)) / G
print(f"weights: routed experts L14-41 FP8 {rout_fp8:.1f} GB (int4 g128 ~{rout_fp8*0.53:.1f} GB); "
      f"non-routed bf16 {2*nonr:.1f} GB / fp8 {nonr:.1f} GB; head fp32 {4*P_head/G:.1f} GB")
opt = adapter * 16 / G
per_tok_act = (2 * 12 + 16 + 12) * S * 2      # saved bf16 stream boundaries at T=3 (+mixer taps)
for mb in (8192, 16384, 24576):
    act_gb = per_tok_act * mb / G
    peak_layer = mb * TOPK * 6144 * 2 / G + mb * 64 * VD * 2 * 6 / G
    print(f"  microbatch {mb}: saved activations {act_gb:.1f} GB + in-layer recompute peak ~{peak_layer:.1f} GB")
print(f"adapter+grad+Adam fp32 {opt:.1f} GB; per-token saved activations {per_tok_act/1e6:.2f} MB at T=3")

# Prelude cache disk
anchor_b = S * 2; engram_b = 2 * 1536 * 2
print(f"cache per token: anchor {anchor_b} B + Engram lookups (2 layers) {engram_b} B + ids 8 B = {anchor_b+engram_b+8} B")
for ntok in (1.6e6, 3.3e6, 15e6, 59e6):
    print(f"  {ntok/1e6:.1f}M tokens -> {ntok*(anchor_b+engram_b+8)/G:.0f} GB")
print(f"prelude 0-13 forward: {2*P_pre/G:.1f} GFLOP/token")
