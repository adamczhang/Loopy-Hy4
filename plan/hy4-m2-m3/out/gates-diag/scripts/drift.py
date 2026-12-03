import json,sys
D="/run/media/adam-zhang/LAB/Projects/hy4-loop-adapter/plan/hy4-m2-m3/out/loop-spec/gpu-fixed/"
pairs=[("stock-off","stock-spec"),("t2-half-off","t2-half-spec"),("t3-half-off","t3-half-spec"),("t2-half-off","t2-half-ngram"),("t2-half-spec","t2-half-sabotage"),("stock-spec","stock-sabotage")]
def load(c,s):
    try: return {p["name"]:p for p in json.load(open(D+c+f"/greedy-{s}.json"))["prompts"]}
    except: return None
for a,b in pairs:
  for s in ("short","long"):
    A,B=load(a,s),load(b,s)
    if not A or not B: continue
    out=[]
    for n in A:
        if n not in B: continue
        x,y=A[n],B[n]; L=0
        while L<min(len(x["ids"]),len(y["ids"])) and x["ids"][L]==y["ids"][L]: L+=1
        ds=[]
        for i in range(min(L+1,len(x["top"]),len(y["top"]))):
            dx={t[0]:t[1] for t in x["top"][i]}; dy={t[0]:t[1] for t in y["top"][i]}
            t=x["ids"][i]
            if t in dx and t in dy: ds.append((abs(dx[t]-dy[t]),i))
        mx=max(ds) if ds else (0,0)
        med=sorted(d for d,_ in ds)[len(ds)//2] if ds else 0
        out.append(f"{n}:div@{L} max{mx[0]:.3f}@{mx[1]} med{med:.4f}")
    print(f"{a}->{b} [{s}]  "+" | ".join(out))
