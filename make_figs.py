import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":"serif","font.size":8,"axes.spines.top":False,"axes.spines.right":False,
    "axes.edgecolor":"#666666","axes.labelcolor":"#191919","xtick.color":"#666666","ytick.color":"#666666",
    "axes.grid":True,"grid.color":"#e6e6e6","grid.linewidth":0.5,"lines.linewidth":1.6})
C=["#257de0","#f47230","#00b894","#f2a600","#ee7fac"]
TXT2="#666666"
R=np.arange(41); NS=200; SEED=0
import sys
raw=dict(np.load(sys.argv[1] if len(sys.argv)>1 else "resultats_etape2c/stats_sous_segmentation.npz"))
scen=["S0_reference","S1_seuil_0.7","S2_seuil_0.9","S3_sans_FLAIR","S4_basse_resolution"]
names={"S0_reference":"Reference","S1_seuil_0.7":"Threshold 0.7","S2_seuil_0.9":"Threshold 0.9",
       "S3_sans_FLAIR":"Missing FLAIR","S4_basse_resolution":"Low resolution"}
S={s:{k.split("__",1)[1]:v for k,v in raw.items() if k.startswith(s+"__")} for s in scen}
def crc(f,a):
    n=len(f); risk=n/(n+1)*f.mean(0)+1/(n+1); ok=np.where(risk<=a)[0]; return ok[0] if ok.size else None
def evaluate(s,method,param):
    f=S[s]["fnr"]; tp=S[s]["tiles"]/S[s]["n_tiles_all"][:,None]*100; n=len(f)
    rng=np.random.default_rng(SEED); out_f=[];out_c=[];radii=[];fb=0
    for _ in range(NS):
        p=rng.permutation(n); c,t=p[:n//2],p[n//2:]
        if method=="fixed": ri=param
        else:
            ri=crc(f[c],param)
            if ri is None: fb+=1; out_f.append(0.0); out_c.append(100.0); radii.append(np.inf); continue
        out_f.append(f[t,ri].mean()); out_c.append(tp[t,ri].mean()); radii.append(R[ri])
    return np.mean(out_f), np.mean(out_c), np.median(radii), fb
# ---------- Figure 2: trade-off on reference scenario
s="S0_reference"; f=S[s]["fnr"]; tp=(S[s]["tiles"]/S[s]["n_tiles_all"][:,None]*100).mean(0)
mf=f.mean(0)
fig,ax=plt.subplots(1,2,figsize=(6.5,2.4))
ax[0].plot(R[:26],mf[:26],color=C[0],marker="o",ms=2.5)
ax[0].set_yscale("log"); ax[0].set_xlabel("Margin $r$ (mm)"); ax[0].set_ylabel("Mean FNR")
ax[1].plot(R[:26],tp[:26],color=C[0],marker="o",ms=2.5)
ax[1].set_xlabel("Margin $r$ (mm)"); ax[1].set_ylabel("Encrypted under $K_{roi}$ (% of tiles)"); ax[1].set_ylim(0,None)
picks={}
for a in [0.05,0.02,0.01]:
    mfnr,mc,rr,_=evaluate(s,"conf",a); picks[a]=int(rr)
for a,r in picks.items():
    for k in (0,1):
        y=mf[r] if k==0 else tp[r]
        ax[k].plot([r],[y],marker="D",ms=5,color=C[1],markeredgecolor="white",markeredgewidth=0.8,zorder=5)
        offs={0.05:(6,6),0.02:(6,6),0.01:(6,6)} if k==0 else {0.05:(4,-13),0.02:(-6,10),0.01:(-8,8)}
        ax[k].annotate(f"$\\alpha$={a:g}",(r,y),textcoords="offset points",xytext=offs[a],fontsize=7,color="#191919")
for k in (0,1):
    ax[k].axvline(5,ls="--",lw=0.8,color=TXT2)
ax[0].text(5.4,5e-4,"fixed 5 mm",fontsize=7,color=TXT2)
ax[1].text(5.4,20,"fixed 5 mm",fontsize=7,color=TXT2)
ax[0].set_title("(a) Segmentation leakage",fontsize=8,loc="left"); ax[1].set_title("(b) Cost",fontsize=8,loc="left")
fig.tight_layout(); fig.savefig("fig_tradeoff.pdf"); fig.savefig("fig_tradeoff.png",dpi=200); plt.close(fig)
# ---------- Figure 3: robustness across scenarios
methods=[("fixed",5,"Fixed 5 mm"),("fixed",8,"Fixed 8 mm"),("conf",0.02,"Conformal $\\alpha$=0.02"),("conf",0.01,"Conformal $\\alpha$=0.01")]
mk=["o","s","^","D"]
res={(s,m[2]):evaluate(s,m[0],m[1]) for s in scen for m in methods}
FLOOR=1e-4
fig,ax=plt.subplots(1,2,figsize=(6.5,2.7))
x=np.arange(len(scen)); off=np.linspace(-0.27,0.27,len(methods))
for k,(meth,par,lab) in enumerate(methods):
    fv=np.array([res[(s,lab)][0] for s in scen]); cv=np.array([res[(s,lab)][1] for s in scen])
    ax[0].scatter(x+off[k],np.maximum(fv,FLOOR),marker=mk[k],s=22,color=C[k],edgecolor="white",linewidth=0.6,label=lab,zorder=3)
    ax[1].bar(x+off[k],cv,width=0.16,color=C[k],edgecolor="white",linewidth=1,label=lab)
for a,ls in [(0.02,"--"),(0.01,":")]:
    ax[0].axhline(a,ls=ls,lw=0.8,color=TXT2); ax[0].text(2.5,a*(1.15 if a==0.02 else 0.62),f"$\\alpha$={a:g}",fontsize=6.5,color=TXT2,ha="center")
ax[0].set_yscale("log"); ax[0].set_ylim(5e-5,1)
ax[0].set_ylabel("Mean test FNR"); ax[1].set_ylabel("Encrypted under $K_{roi}$ (% of tiles)")
for a in ax:
    a.set_xticks(x); a.set_xticklabels([names[s] for s in scen],rotation=20,ha="right")
ax[0].text(3+off[2],2.2e-4,"0 (fallback)",fontsize=6,color="#191919",ha="center")
ax[0].set_title("(a) Leakage vs. target",fontsize=8,loc="left"); ax[1].set_title("(b) Cost",fontsize=8,loc="left")
h,l=ax[0].get_legend_handles_labels()
fig.legend(h,l,loc="upper center",ncol=4,frameon=False,fontsize=7,bbox_to_anchor=(0.5,1.02))
fig.tight_layout(rect=(0,0,1,0.93)); fig.savefig("fig_robustness.pdf"); fig.savefig("fig_robustness.png",dpi=200); plt.close(fig)
# ---------- Table: main results on reference
rows=[("U-Net only ($r=0$)","fixed",0,"none"),("Fixed margin 5 mm \\citep{hu2026tasr}","fixed",5,"none"),
      ("Conformal, $\\alpha=0.05$","conf",0.05,"$\\mathbb{E}[\\mathrm{FNR}]\\le 0.05$"),
      ("Conformal, $\\alpha=0.02$","conf",0.02,"$\\mathbb{E}[\\mathrm{FNR}]\\le 0.02$"),
      ("Conformal, $\\alpha=0.01$","conf",0.01,"$\\mathbb{E}[\\mathrm{FNR}]\\le 0.01$")]
lines=["\\begin{table}[t]","\\centering","\\caption{Segmentation leakage and cost on the reference setting (284 test volumes, 200 random calibration/test splits). FNR: mean fraction of the lesion outside the protected tiles; p95: 95th percentile over images.}","\\label{tab:main}","\\footnotesize","\\begin{tabular}{@{}lccccc@{}}","\\toprule","Method & Margin (mm) & Mean FNR (\\%) & FNR p95 (\\%) & Tiles under $K_{\\roi}$ (\\%) & Guarantee \\\\","\\midrule"]
f=S[s]["fnr"]
for lab,m,p,g in rows:
    mfnr,mc,rr,fb=evaluate(s,m,p); ri=int(min(rr,40))
    lines.append(f"{lab} & {rr:.0f} & {mfnr*100:.2f} & {np.percentile(f[:,ri],95)*100:.1f} & {mc:.1f} & {g} \\\\")
lines+=["\\bottomrule","\\end{tabular}","\\end{table}"]
open("table_main.tex","w").write("\n".join(lines)+"\n")
print("\n".join(lines))
for s in scen:
    print(names[s],{lab:tuple(round(v,4) for v in res[(s,lab)][:3]) for _,_,lab in methods})
