import numpy as np
from scipy.stats import binom
import sys
raw=dict(np.load(sys.argv[1] if len(sys.argv)>1 else "resultats_etape2c/stats_sous_segmentation.npz"))
scen=sorted({k.split("__")[0] for k in raw})
def h1(a,b):
    a=np.clip(a,1e-12,1-1e-12); return a*np.log(a/b)+(1-a)*np.log((1-a)/(1-b))
def hb_pval(rhat,n,a):
    t1=np.exp(-n*h1(np.minimum(rhat,a),a)) if rhat<a else 1.0
    t2=np.e*binom.cdf(np.ceil(n*rhat),n,a)
    return min(t1,t2)
def rcps(L,a,d):
    n=L.shape[0]; R=L.mean(0)
    # monotone non-increasing: scan from largest r downward, keep last r with p<=d contiguous
    ok=[hb_pval(R[r],n,a)<=d for r in range(L.shape[1])]
    # smallest r such that all r'>=r ok
    rr=None
    for r in range(L.shape[1]-1,-1,-1):
        if ok[r]: rr=r
        else: break
    return rr
def crc(L,a):
    n=L.shape[0]; risk=n/(n+1)*L.mean(0)+1/(n+1); w=np.where(risk<=a)[0]; return int(w[0]) if w.size else None
rng=np.random.default_rng(0)
for s in scen:
    F=raw[s+"__fnr"]; T=raw[s+"__tiles"]/raw[s+"__n_tiles_all"][:,None]
    nV=len(F); sp=[rng.permutation(nV) for _ in range(200)]
    print("==",s)
    for a in [0.10,0.05,0.02]:
        for meth in ["CRC","RCPS d=0.1"]:
            ex,co,fb,rs=[],[],0,[]
            for p in sp:
                c,t=p[:nV//2],p[nV//2:]
                r=crc(F[c],a) if meth=="CRC" else rcps(F[c],a,0.1)
                if r is None: fb+=1; ex.append(0.); co.append(1.); continue
                ex.append(F[t,r].mean()); co.append(T[t,r].mean()); rs.append(r)
            ex=np.array(ex)
            print(f"a={a:.2f} {meth:<11} r_med={np.median(rs) if rs else 'fb'} expo={ex.mean()*100:.2f}% viol={np.mean(ex>a)*100:.0f}% cost={np.mean(co)*100:.1f}% fallback={fb}")
