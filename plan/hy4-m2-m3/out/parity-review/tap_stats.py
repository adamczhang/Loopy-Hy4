import numpy as np, sys
from pathlib import Path
A=Path(sys.argv[1]); B=Path(sys.argv[2]); N=161
def tap(d,name,width):
    f=list((d/"taps").glob(f"0--*dbg.{name}.bin")); assert len(f)==1,(name,f)
    u=np.fromfile(f[0],dtype="<u2").astype(np.uint32)<<16
    return u.view(np.float32).reshape(-1,width)[:N].astype(np.float64)
def rel(a,b): return np.linalg.norm(a-b)/np.linalg.norm(b)
print("tap          W     rms     max/rms  row0share top5share  keptn(max/128)->relL2  ulp-relL2   served-vs-f16")
for i in (0,1,2,5,11):
    for name,w in ((f"ffn_in_norm.{i}",3072),(f"mlp_out.{i}",3072),(f"resid_mid.{i}",12288),(f"resid.{i}",12288)):
        a=tap(A,name,w); b=tap(B,name,w)
        rms=np.sqrt((a**2).mean()); mx=np.abs(a).max()
        rn=(a**2).sum(1); share0=rn[0]/rn.sum(); top5=np.sort(rn)[-5:].sum()/rn.sum()
        # bf16 half-ulp bound per element relative to its own magnitude: 2^-9
        print(f"{name:13s}{w:6d} {rms:8.3f} {mx/rms:8.1f}  {share0:7.3f}  {top5:7.3f}   {mx/128/rms:10.3f}           {2**-9:.5f}   {rel(b,a):.5f}")
# per-row profile for mlp_out.0
a=tap(A,"mlp_out.0",3072); rn=np.sqrt((a**2).sum(1))
print("mlp_out.0 row norms: row0 %.1f median %.1f max %.1f argmax %d"%(rn[0],np.median(rn),rn.max(),rn.argmax()))
e=tap(A,"embed",3072); en=np.sqrt((e**2).sum(1)); print("embed row norms: row0 %.3f median %.3f"%(en[0],np.median(en)))
