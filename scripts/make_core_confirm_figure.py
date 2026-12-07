import glob, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, LinearSegmentedColormap
p=sorted(glob.glob("/home/claude/anticipatory-balance/results/gpu_confirm_n64_*/nominal/declared/episodes.csv"))[-1]
d=pd.read_csv(p)
arms=[("none","No correction"),("heuristic_gate","Confidence gate"),("wm_inverse","RSSM uncertainty weight"),("estimated_inverse","RLS inverse"),("wm_cautious","RSSM cautious CE"),("wm_rollout","RSSM imagined rollout"),("oracle","Oracle (privileged)")]
col={"none":"#7f8793","heuristic_gate":"#d9822b","wm_inverse":"#d9822b","estimated_inverse":"#1f6f9e","wm_cautious":"#17896e","wm_rollout":"#17896e","oracle":"#33383f"}
g=d[d.family=="gain_055"].copy(); g["env"]=g.scenario_id.str.extract(r"env(\d+)").astype(int)
L=g.pivot(index="env",columns="method",values="postfault_loss"); F=g.pivot(index="env",columns="method",values="fell").astype(bool)
T=g[g.method=="none"].set_index("env").termination_step
order=T.sort_values().index          # scenarios sorted by when the uncorrected walker falls
H=d[d.family=="healthy"].copy()
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8})
fig=plt.figure(figsize=(7.4,2.9))
gs=fig.add_gridspec(1,2,width_ratios=[2.1,1],wspace=0.17,left=0.20,right=0.985,top=0.85,bottom=0.18)
ax=fig.add_subplot(gs[0]); bx=fig.add_subplot(gs[1])
cmap=LinearSegmentedColormap.from_list("q",["#e8f4f1","#7fc4b4","#2f8f8a","#245a7a","#4a2a63"])
M=np.array([L.loc[order,a].values for a,_ in arms])
im=ax.imshow(M,aspect="auto",cmap=cmap,norm=LogNorm(vmin=0.025,vmax=4),interpolation="nearest")
for r,(a,_) in enumerate(arms):
    fx=np.where(F.loc[order,a].values)[0]
    ax.scatter(fx,np.full_like(fx,r),marker="x",s=9,color="#c0392b",lw=0.8,zorder=3)
ax.set_yticks(range(len(arms))); ax.set_yticklabels([n for _,n in arms],fontsize=8)
for r,(a,_) in enumerate(arms):
    ax.get_yticklabels()[r].set_color("#1b1f24")
    ax.text(64.2,r,f"{int(F[a].sum())}/64",va="center",ha="left",fontsize=8.5,fontweight="bold",color=col[a])
ax.set_xlim(-0.5,63.5); ax.set_xticks([0,15,31,47,63]); ax.set_xticklabels(["1","16","32","48","64"])
ax.set_xlabel("64 paired scenarios, ordered by when the uncorrected walker falls")
ax.tick_params(length=0)
for s in ax.spines.values(): s.set_visible(False)
fig.text(0.01,0.945,"(a) Every severe-fault episode: loss (colour), fall (×)",fontsize=9,fontweight="bold",va="center")
for y in np.arange(-0.5,len(arms),1): ax.axhline(y,color="white",lw=1.2)
cax=fig.add_axes([0.30,0.905,0.22,0.025]); cb=fig.colorbar(im,cax=cax,orientation="horizontal")
cb.set_ticks([0.03,0.1,0.3,1,3]); cb.set_ticklabels(["0.03","0.1","0.3","1","3"]); cb.ax.tick_params(labelsize=6.5,length=2); cax.xaxis.set_ticks_position("bottom"); cax.text(1.03,0.5,"capped loss (log)",transform=cax.transAxes,fontsize=6.8,va="center")
cb.outline.set_visible(False)
# (b) healthy offset strip
rng=np.random.default_rng(3)
mask={"estimated_inverse":"29 targets","wm_cautious":"12 legs","wm_rollout":"12 legs"}
for r,(a,_) in enumerate(arms):
    v=H[H.method==a].harmful_offset_rad.values
    bx.scatter(v,r+rng.uniform(-0.28,0.28,len(v)),s=5,color=col[a],alpha=.55,lw=0,zorder=3)
    bx.plot([np.median(v)]*2,[r-0.38,r+0.38],color="#1b1f24",lw=1.6,zorder=4)
    t=f"{v.mean():.4f}" if v.mean()>0 else "0"
    bx.text(0.139,r-(0.12 if a in mask else 0),t,va="center",ha="right",fontsize=8.2)
    if a in mask: bx.text(0.139,r+0.2,mask[a],va="center",ha="right",fontsize=6.8,style="italic",color="#59616b")
bx.set_ylim(len(arms)-0.5,-0.5); bx.set_yticks([]); bx.set_xlim(-0.003,0.14); bx.set_xticks([0,.04,.08])
bx.set_xlabel("healthy-plant offset (rad)"); bx.grid(axis="x",color="#e0e3e7",lw=0.6,zorder=0)
for s in ("top","right","left"): bx.spines[s].set_visible(False)
bx.tick_params(length=0)
for y in np.arange(0.5,len(arms)-0.5,1): bx.axhline(y,color="#eef0f2",lw=0.8,zorder=0)
fig.text(0.715,0.945,"(b) Healthy plant: offset",fontsize=9,fontweight="bold",va="center")
fig.savefig("core_confirm_v2.pdf"); fig.savefig("core_confirm_v2.png",dpi=170)
