import csv, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
T="/home/claude/pr_src/AA228_peer_review/tables/"
rows=list(csv.DictReader(open(T+"confirm_metrics.csv")))
iv={r["method"]:r for r in csv.DictReader(open(T+"confirm_plot_intervals.csv"))}
names=["No correction","Confidence gate","RSSM weight","RLS inverse","RSSM cautious","RSSM rollout","Oracle (priv.)"]
lab={"No correction":"No correction","Confidence gate":"Confidence gate","RSSM weight":"RSSM uncertainty\nweight","RLS inverse":"RLS inverse","RSSM cautious":"RSSM cautious CE","RSSM rollout":"RSSM imagined\nrollout","Oracle (priv.)":"Oracle (privileged)"}
src={"No correction":"No adapter","Confidence gate":"Confidence gate","RSSM weight":"RSSM uncertainty","RLS inverse":"RLS inverse","RSSM cautious":"RSSM cautious","RSSM rollout":"RSSM rollout","Oracle (priv.)":"Oracle"}
d={r["method"]:r for r in rows}
col={"No correction":"#7f8793","Confidence gate":"#d9822b","RSSM weight":"#d9822b","RLS inverse":"#1f6f9e","RSSM cautious":"#17896e","RSSM rollout":"#17896e","Oracle (priv.)":"#33383f"}
n=64
term=[int(d[src[m]]["severe_terminations_of_64"]) for m in names]
loss=[float(d[src[m]]["severe_loss"]) for m in names]
off=[float(d[src[m]]["healthy_offset_rad"]) for m in names]
def wilson(k,n,z=1.96):
    p=k/n; den=1+z*z/n; c=(p+z*z/(2*n))/den; h=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den; return max(c-h,0),min(c+h,1)
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9})
fig,axs=plt.subplots(1,3,figsize=(7.4,3.05),sharey=True,gridspec_kw={"wspace":0.08,"width_ratios":[1,1,1]})
y=np.arange(len(names))[::-1]
for ax in axs:
    for lo,hi,c in ((-0.5+0,1.5-0.0,"#f6efe6"),(1.5,2.5,None)):
        pass
    ax.axhspan(y[2]-0.5,y[1]+0.5,color="#fbeee0",zorder=0,lw=0)   # withholding rules
    ax.axhspan(y[5]-0.5,y[3]+0.5,color="#e6f2f4",zorder=0,lw=0)   # acting rules
    ax.set_ylim(-0.6,len(names)-0.4); ax.tick_params(length=0)
    for s in ("top","right","left"): ax.spines[s].set_visible(False)
    ax.grid(axis="x",color="#d9dde2",lw=0.6,zorder=1); ax.set_axisbelow(True)
# (a) terminations
ax=axs[0]
for yi,m,k in zip(y,names,term):
    ax.barh(yi,k/n,height=0.58,color=col[m],zorder=3)
    lo,hi=wilson(k,n); ax.plot([lo,hi],[yi,yi],color="#1b1f24",lw=1.1,zorder=4)
    ax.text(max(k/n,wilson(k,n)[1])+0.03,yi,f"{k}/{n}",va="center",ha="left",fontsize=8.5,fontweight="bold" if k else "normal",color="#1b1f24")
ax.set_xlim(0,1.3); ax.set_xticks([0,.5,1]); ax.set_xlabel("Terminated fraction")
ax.set_yticks(y); ax.set_yticklabels([lab[m] for m in names],fontsize=8.6)
ax.set_title("(a) Severe fault: falls",fontsize=9.5,fontweight="bold",loc="left")
# (b) loss, log
ax=axs[1]
for yi,m,v in zip(y,names,loss):
    ax.hlines(yi,0.02,v,color=col[m],lw=2.2,zorder=3,alpha=.85)
    ax.plot([v],[yi],"o",ms=7,color=col[m],zorder=4,mec="white",mew=0.8)
    lo,hi=float(iv[m]["loss_lo"]),float(iv[m]["loss_hi"]); ax.plot([lo,hi],[yi,yi],color="#1b1f24",lw=1.1,zorder=5)
    ax.text(22,yi,f"{v:.3f}" if v<1 else f"{v:.2f}",va="center",ha="right",fontsize=8.5,color="#1b1f24")
ax.set_xscale("log"); ax.set_xlim(0.02,25); ax.set_xticks([0.03,0.1,0.3,1,3]); ax.set_xticklabels(["0.03","0.1","0.3","1","3"])
ax.set_xlabel("Capped tracking loss (log)")
ax.set_title("(b) Severe fault: loss",fontsize=9.5,fontweight="bold",loc="left")
# (c) offset
ax=axs[2]
mask={"RLS inverse":"29 targets","RSSM cautious":"12 legs","RSSM rollout":"12 legs"}
for yi,m,v in zip(y,names,off):
    ax.barh(yi,v,height=0.58,color=col[m],zorder=3)
    lo,hi=float(iv[m]["offset_lo"]),float(iv[m]["offset_hi"]); ax.plot([lo,hi],[yi,yi],color="#1b1f24",lw=1.1,zorder=4)
    t=f"{v:.4f}" if v>0 else "0"
    ax.text(v+0.003,yi+(0.0 if m not in mask else 0.17),t,va="center",ha="left",fontsize=8.5,color="#1b1f24")
    if m in mask: ax.text(v+0.003,yi-0.2,mask[m],va="center",ha="left",fontsize=7.2,color="#59616b",style="italic")
ax.set_xlim(0,0.115); ax.set_xticks([0,.04,.08]); ax.set_xlabel("Healthy-plant offset (rad)")
ax.set_title("(c) Healthy plant: offset",fontsize=9.5,fontweight="bold",loc="left")
# group labels
fig.legend(handles=[Patch(color="#d9822b",label="withhold correction"),Patch(color="#1f6f9e",label="RLS: act at once"),Patch(color="#17896e",label="RSSM: act / modulate"),Patch(color="#7f8793",label="none"),Patch(color="#33383f",label="oracle")],
           loc="upper center",ncol=5,frameon=False,fontsize=8,bbox_to_anchor=(0.5,1.02),handlelength=1.1,columnspacing=1.4)
fig.subplots_adjust(left=0.185,right=0.995,top=0.855,bottom=0.17)
fig.savefig("core_confirm_new.pdf"); fig.savefig("core_confirm_new.png",dpi=170)
