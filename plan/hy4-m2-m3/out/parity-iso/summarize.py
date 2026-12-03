"""Summarize parity-iso reports: python3 -I summarize.py ISO.json [CHAINED.json] (numpy-free, no torch)."""
import json
import sys

TAP = 2.0 ** -7


INT8 = 0.0130  # layer 0, CPU: trainer f32 MLP with keptn's int8 Hadamard activation quantiser vs without


def verdict(err, floors):
    """precision: within max(2^-7, 2 x each floor); int8: within twice the engine's int8-activation effect
    (measured at layer 0, not in either floor); MISMATCH: over 0.05 (a wrong weight or layout gives order 1)."""
    bound = max([TAP] + [2 * f for f in floors if f is not None])
    if err <= bound:
        return "precision", bound
    return ("int8-activations" if err <= max(bound, 2 * INT8) else
            "MISMATCH" if err > max(0.05, 2 * bound) else "borderline"), bound


def iso(path):
    r = json.load(open(path))
    print(f"## {path.rsplit('/', 1)[-1]}: gate pass={r['pass']} failures={r['failures']}")
    print(f"isolated MLP (diagnostic): {r.get('isolated_mlp')}\n")
    print("| layer | MLP | tap | BF16 err | f32 err | engine floor | trainer floor | current limit | proposed | verdict |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    worst = []
    for row in r.get("isolation_table", []):
        own, f32, prop = row.get("trainer_floor", {}), row.get("f32", {}), row.get("proposed", {})
        taps = [("isolated mlp_out", row.get("isolated_mlp_out"), f32.get("isolated_mlp_out"),
                 row.get("mlp_out_engine_floor"), own.get("isolated_mlp_out"), TAP, TAP)]
        for key, name, f32key in (("residual", "resid", "residual_rel_l2"), ("ffn_in", "ffn_in", "ffn_in"),
                                  ("mlp_out", "mlp_out", "mlp_out")):
            if key in row:
                taps.append((key, row[key], f32.get(f32key), row[f"{key}_engine_floor"], own.get(name),
                             row[f"{key}_limit"], prop.get(key)))
        detail = "ffn_in" in row
        for tap, err, e32, efl, tfl, cur, pro in taps:
            if err is None:
                continue
            v, bound = verdict(err, [efl, tfl])
            worst.append((v, row["layer"], tap, err, bound))
            if detail or v != "precision" or row["layer"] in (0, 1):
                fmt = lambda x: "-" if x is None else f"{x:.4f}"
                print(f"| {row['layer']} | {row['mlp']} | {tap} | {fmt(err)} | {fmt(e32)} | {fmt(efl)} | {fmt(tfl)}"
                      f" | {fmt(cur)} | {fmt(pro)} | {v} |")
    bad = [w for w in worst if w[0] != "precision"]
    print(f"\n{len(worst) - len(bad)} of {len(worst)} taps within max(2^-7, 2x floors); others: {bad}\n")


def chained(path):
    r = json.load(open(path))
    print(f"## {path.rsplit('/', 1)[-1]}: gate pass={r['pass']} failures={r['failures']}")
    for i in ("11", "21", "41"):
        row = r["layers"].get(i, {})
        print(f"- resid.{i}: {row.get('residual_rel_l2', 0):.4f} (limit {row.get('residual_limit', 0):.4f}, "
              f"engine e2e floor {r['engine_floor'].get('resid.' + i, 0):.4f})")
    h = r.get("head") or {}
    print(f"- head: KL {h.get('mean_kl', 0):.2e}, top-1 {h.get('top1', 0):.3f}, limits {h.get('limits')}")


iso(sys.argv[1])
if len(sys.argv) > 2:
    chained(sys.argv[2])
