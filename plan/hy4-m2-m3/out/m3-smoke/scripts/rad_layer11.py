"""m3-smoke step 3: m350 RAD layer 11 forward + backward on one R9700 (smoke, not parity).

Builds the Hy4 backend on meta, loads only token_embd + layer 11 (trunk, Engram lookup/projections, routed
experts via RadExperts) onto the card, runs one 256-token row through layer 11 under non-reentrant checkpointing
(as training does), backpropagates, and times decode per layer visit.

Usage: python rad_layer11.py CONFIG [--verify] [--tokens 256]
"""
import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from loop_trainer.hy4 import Hy4Backend
from loop_trainer.hy4_rad import _config, _load_engram_lookup, _load_layer, _read_state
from loop_trainer.rad import RadFile, project_verification_dir
from loop_trainer.rad_weights import RadWeightProvider

p = argparse.ArgumentParser()
p.add_argument("config", type=Path)
p.add_argument("--verify", action="store_true")
p.add_argument("--tokens", type=int, default=256)
p.add_argument("--layer", type=int, default=11)
args = p.parse_args()
cfg = json.loads(args.config.read_text())
dev = torch.device("cuda")
log = lambda **kw: print(json.dumps(kw), flush=True)  # noqa: E731

t0 = time.monotonic()
# Verify off: no expected digest -> no hash (the PM hashed this file at 08:09, out/pm/m350-sha256.txt, matched).
rad = RadFile(Path(cfg["rad_path"]), expected_sha256=cfg["rad_sha256"] if args.verify else None,
              revision=cfg["base_revision"],
              verification_dir=project_verification_dir(), force_recheck=args.verify)
log(event="rad_open", verify=args.verify, seconds=round(time.monotonic() - t0, 1))


class TimedProvider(RadWeightProvider):
    """Count and time every decode_into (CPU reference decode + copy to the card)."""

    def __init__(self, *a):
        super().__init__(*a)
        self.calls, self.seconds = 0, 0.0

    def decode_into(self, out, entry, start, stop):
        torch.cuda.synchronize()
        tick = time.perf_counter()
        super().decode_into(out, entry, start, stop)
        torch.cuda.synchronize()
        self.seconds += time.perf_counter() - tick
        self.calls += 1

    def take(self):
        result = (self.calls, self.seconds)
        self.calls, self.seconds = 0, 0.0
        return result


weights = TimedProvider(rad, dev, torch.bfloat16)
config = _config(rad)
with torch.device("meta"):
    backend = Hy4Backend(config, init_weights=False)
backend.rotary_emb = type(backend.rotary_emb)(config, device=dev).to(dev)
L, prefix = args.layer, f"blk.{args.layer}."
t0 = time.monotonic()
_read_state(weights, backend.embed_tokens, "", {"weight": "token_embd.weight"})
layer = backend.layers[L]
_load_layer(weights, layer, prefix)
if layer.engram_layer is not None:
    layer.engram_layer.fp8_embedding = False
    _load_engram_lookup(weights, layer.engram_layer, prefix)
calls, secs = weights.take()
torch.cuda.synchronize()
log(event="load", layer=L, seconds=round(time.monotonic() - t0, 1), decode_calls=calls, decode_s=round(secs, 1),
    allocated_gib=round(torch.cuda.memory_allocated() / 2**30, 3),
    meta_params=sum(p.is_meta for p in backend.parameters()))

g = torch.Generator().manual_seed(0)
ids = torch.randint(1000, 100000, (1, args.tokens), generator=g).to(dev)
with torch.no_grad():
    hidden = backend.embed_tokens(ids).repeat(1, 1, backend.hc_mult)
lookups = {}
if layer.engram_layer is not None:
    pad = config.engram_pad_id
    ngrams = torch.stack([F.pad(ids, (o, 0), value=pad)[:, :ids.shape[1]]
                          for o in range(config.engram_max_ngram_size)], dim=-1)
    lookups[L] = layer.engram_layer.lookup(ngrams)
context = backend._context(ids, None, hidden, lookups)
weights.take()
torch.cuda.reset_peak_memory_stats()
base_alloc = torch.cuda.memory_allocated()

results = []
for trial in range(2):
    x = hidden.detach().clone().requires_grad_()
    torch.cuda.synchronize()
    tick = time.perf_counter()
    out = checkpoint(backend.run_layer, L, x, context, 0, use_reentrant=False)
    torch.cuda.synchronize()
    fwd = time.perf_counter() - tick
    fcalls, fdec = weights.take()
    loss = out.float().pow(2).mean()
    tick = time.perf_counter()
    loss.backward()
    torch.cuda.synchronize()
    bwd = time.perf_counter() - tick
    bcalls, bdec = weights.take()
    results.append(dict(trial=trial, fwd_s=round(fwd, 3), fwd_decode_calls=fcalls, fwd_decode_s=round(fdec, 3),
                        bwd_s=round(bwd, 3), bwd_decode_calls=bcalls, bwd_decode_s=round(bdec, 3),
                        out_finite=bool(out.isfinite().all()), grad_finite=bool(x.grad.isfinite().all()),
                        grad_absmax=float(x.grad.abs().max()), out_absmax=float(out.abs().max())))
    log(event="visit", **results[-1])

# Routing stats for the row (how many distinct experts one 256-token visit touches).
with torch.no_grad():
    log(event="memory", tokens=args.tokens, base_alloc_gib=round(base_alloc / 2**30, 3),
        peak_alloc_gib=round(torch.cuda.max_memory_allocated() / 2**30, 3),
        peak_reserved_gib=round(torch.cuda.max_memory_reserved() / 2**30, 3))
rad.close()
