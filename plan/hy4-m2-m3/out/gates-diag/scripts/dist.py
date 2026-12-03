import json
import sys; GMAX=float(sys.argv[1])
D="/run/media/adam-zhang/LAB/Projects/hy4-loop-adapter/plan/hy4-m2-m3/out/loop-spec/gpu-fixed/"
def load(c,s):
    try: return {p["name"]:p for p in json.load(open(D+c+f"/greedy-{s}.json"))["prompts"]}
    except: return {}
for a,b in [("stock-off","stock-spec"),("t2-half-off","t2-half-spec"),("t3-half-off","t3-half-spec"),("t2-half-off","t2-half-ngram")]:
  v=[]
  for s in ("short","long"):
    A,B=load(a,s),load(b,s)
    for n in A:
      if n not in B: continue
      x,y=A[n],B[n]; L=0
      while L<min(len(x["ids"]),len(y["ids"])) and x["ids"][L]==y["ids"][L]: L+=1
      for i in range(1,min(L+1,len(x["top"]),len(y["top"]))):
        tx=x["top"][i]; t1,t2=tx[0][0],tx[1][0]
        dy={t[0]:t[1] for t in y["top"][i]}
        if t1 in dy and t2 in dy and tx[0][1]-tx[1][1]<GMAX:
          v.append((abs((tx[0][1]-tx[1][1])-(dy[t1]-dy[t2])),n,i))
  v.sort(); k=len(v); q=lambda p:round(v[min(k-1,int(p*k))][0],3)
  print(f"{a}->{b}: n={k} p50={q(.5)} p90={q(.9)} p99={q(.99)} max={v[-1][0]:.3f} top3={[(round(d,3),n,i) for d,n,i in v[-3:]]} n>0.3={sum(d>0.3 for d,_,_ in v)}")
