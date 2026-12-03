"""pytorch #199265 check: RMSNorm/LayerNorm weight grads on gfx1201 vs CPU (odd-indexed grads dropped when broken)."""
import torch
torch.manual_seed(0)
for mod in (torch.nn.RMSNorm(1024), torch.nn.LayerNorm(1024)):
    x = torch.randn(4, 64, 1024)
    out = {}
    for dev in ("cpu", "cuda"):
        for dt in (torch.float32, torch.bfloat16):
            m = type(mod)(1024).to(dev, dt)
            with torch.no_grad():
                m.weight.copy_(torch.linspace(0.5, 1.5, 1024))
            m(x.to(dev, dt)).float().pow(2).sum().backward()
            out[(dev, dt)] = m.weight.grad.float().cpu()
    for dt in (torch.float32, torch.bfloat16):
        g, r = out[("cuda", dt)], out[("cpu", dt)]
        rel = float((g - r).abs().max() / r.abs().max())
        print(type(mod).__name__, dt, "odd_zero_frac", float((g[1::2] == 0).float().mean()), "max_rel_err_vs_cpu", round(rel, 5))
