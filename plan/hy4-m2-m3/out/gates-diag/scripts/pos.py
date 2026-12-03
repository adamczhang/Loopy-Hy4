import json,sys
D="/run/media/adam-zhang/LAB/Projects/hy4-loop-adapter/plan/hy4-m2-m3/out/loop-spec/gpu-fixed/"
name=sys.argv[1]; s=sys.argv[2]; lo,hi=int(sys.argv[3]),int(sys.argv[4]); cases=sys.argv[5].split(",")
for c in cases:
    try: d=json.load(open(D+c+f"/greedy-{s}.json"))
    except Exception as e: print(c,"missing");continue
    r=[p for p in d["prompts"] if p["name"]==name][0]
    print(c, "P",r["prompt_tokens"],"ids",r["ids"][lo:hi])
    for i in range(lo,min(hi,len(r["top"]))):
        print("   ",i,[(t[0],round(t[1],3)) for t in r["top"][i]])
