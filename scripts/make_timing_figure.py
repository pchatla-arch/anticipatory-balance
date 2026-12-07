import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
R="/home/claude/anticipatory-balance/results/"
leg=np.array(json.load(open(R+"bench_dev_wm_v0/declared/actuators.json"))["leg_mask"],bool)
src=[("Oracle (privileged)",R+"bench_dev_cpu_v1_frozen/declared","oracle","#33383f"),
     ("RLS inverse",R+"bench_dev_cpu_v1_frozen/declared","estimated_inverse","#1f6f9e"),
     ("RSSM rollout",R+"bench_dev_wm_v0/declared","wm_rollout","#17896e"),
     ("RSSM uncertainty weight",R+"bench_dev_wm_v0/declared","wm_inverse","#d9822b"),
     ("Confidence gate",R+"bench_dev_cpu_v1_frozen/declared","heuristic_gate","#b3402e")]
lo,hi=-10,100
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":7})
fig,(a,b)=plt.subplots(2,1,figsize=(3.45,4.1),gridspec_kw={"height_ratios":[1.25,1],"hspace":0.55})
x=np.arange(lo,hi)*20
a.axvspan(77*20,hi*20,color="#f4e6e3",lw=0,zorder=0)
a.text(1990,0.14,"uncorrected walker\nterminates (77–116 ticks)",ha="right",va="top",fontsize=5.8,color="#9a4a3e")
for name,d,m,c in src:
    t=np.load(f"{d}/trace_gain_055_declared_{m}.npz"); req=np.abs(t["requested"][:,:,leg]).mean(-1); on=t["onset"].astype(int)
    rows=[]
    for e in range(req.shape[1]):
        idx=np.arange(on[e]+lo,on[e]+hi); ok=(idx>=0)&(idx<req.shape[0]); r=np.full(hi-lo,np.nan); r[ok]=req[idx[ok],e]; rows.append(r)
    y=np.nanmean(rows,0)
    k=3; ys=np.convolve(np.pad(y,(k//2,k//2),mode="edge"),np.ones(k)/k,mode="valid")
    a.plot(x,ys,color=c,lw=1.5 if name!="Oracle (privileged)" else 1.2,ls="-" if name!="Oracle (privileged)" else "--",label=name,zorder=3)
a.axvline(0,color="k",lw=0.7,ls=":")
a.set_xlim(-200,2000); a.set_xticks([0,500,1000,1500,2000]); a.set_ylim(0,0.175); a.set_xlabel("time since fault onset (ms)"); a.set_ylabel("leg-mean |requested offset| (rad)")
a.legend(fontsize=5.8,frameon=False,loc="upper center",bbox_to_anchor=(0.52,1.0),ncol=2,handlelength=1.5,labelspacing=0.2,columnspacing=0.9)
a.set_title("(a) Correction build-up",fontsize=7.6,fontweight="bold",loc="left")
for s in ("top","right"): a.spines[s].set_visible(False)
# (b)
rows=[("RSSM rollout",100,200,"0/64","#17896e"),("RLS inverse",120,400,"0/64","#1f6f9e"),("RSSM weight",380,200,"50/64","#d9822b"),("Confidence gate",800,400,"54/64","#b3402e")]
yy=np.arange(len(rows))[::-1]
b.axvspan(300,1010,color="#f4e6e3",lw=0,zorder=0)
b.axvline(300,color="#9a4a3e",lw=1.0,ls="--",zorder=1)
b.text(315,3.55,"oracle delays beyond ~300 ms\nbegin to fail (dev + confirm)",fontsize=5.4,color="#9a4a3e",va="center",ha="left")
for yi,(n,t,s,f,c) in zip(yy,rows):
    b.plot([t,s] if s>t else [s,t],[yi,yi],color="#aab0b8",lw=1.0,zorder=2)
    b.plot([s],[yi],"D",ms=4.4,mfc="white",mec=c,mew=1.2,zorder=3)
    b.plot([t],[yi],"o",ms=6.5,color=c,zorder=4)
    b.text(1040,yi,f,va="center",ha="left",fontsize=7.6,fontweight="bold",color=c)
b.set_yticks(yy); b.set_yticklabels([r[0] for r in rows],fontsize=6.6)
b.set_xlim(0,1300); b.set_ylim(-0.6,4.0); b.set_xticks([0,200,400,600,800,1000]); b.set_xlabel("time (ms), declared telemetry")
b.text(1040,3.55,"falls /64",fontsize=5.6,va="center",ha="left",color="#444")
b.plot([],[],"o",color="#555",ms=5.5,label="correction reaches half of oracle's"); b.plot([],[],"D",mfc="white",mec="#555",ms=4,mew=1.1,label="estimate settles (replay)")
b.legend(fontsize=5.6,frameon=False,loc="upper center",bbox_to_anchor=(0.45,-0.3),ncol=1,handletextpad=0.3,borderaxespad=0.1)
b.set_title("(b) Reaction time vs. outcome",fontsize=7.6,fontweight="bold",loc="left")
for s in ("top","right","left"): b.spines[s].set_visible(False)
b.tick_params(axis="y",length=0); b.grid(axis="x",color="#e0e3e7",lw=0.5,zorder=0)
fig.subplots_adjust(left=0.25,right=0.955,top=0.955,bottom=0.16)
fig.savefig("fig5_timing.pdf"); fig.savefig("fig5_timing.png",dpi=200)
