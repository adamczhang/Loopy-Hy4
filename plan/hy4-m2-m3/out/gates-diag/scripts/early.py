import json
D="/run/media/adam-zhang/LAB/Projects/hy4-loop-adapter/plan/hy4-m2-m3/out/loop-spec/gpu-fixed/"
def load(c,s):
    try: return {p["name"]:p for p in json.load(open(D+c+f"/greedy-{s}.json"))["prompts"]}
    except: return {}
def gap12(top): return round(top[0][1]-top[1][1],3)
for s in ("short","long"):
  cs={c:load(c,s) for c in ["stock-off","stock-spec","t2-half-off","t2-half-spec","t3-half-off","t3-half-spec"]}
  for n in cs["stock-off"]:
    row=[]
    for pos in (0,1,2,3):
      row.append(f"p{pos}: "+" ".join(f"{gap12(cs[c][n]['top'][pos]) if n in cs[c] else '-'}" for c in cs))
    print(n.ljust(12)," || ".join(row))
