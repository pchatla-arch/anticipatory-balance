#!/usr/bin/env python3
"""Create publication figures from audited saved results; no simulator invoked."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLORS={"none":"#4B5563","oracle":"#D97706","estimated_inverse":"#7C3AED","heuristic_gate":"#0479AB"}
LABELS={"none":"No correction","oracle":"Oracle","estimated_inverse":"Bounded inverse","heuristic_gate":"Heuristic gate"}


def main(raw, gpu_path, cpu_path, out):
    out.mkdir(parents=True,exist_ok=True)
    gpu=json.loads(gpu_path.read_text()); cpu=json.loads(cpu_path.read_text())
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,
        "axes.spines.right":False,"axes.titleweight":"bold","axes.labelcolor":"#27303D",
        "xtick.color":"#27303D","ytick.color":"#27303D","axes.edgecolor":"#9CA3AF",
        "grid.color":"#E5E7EB","grid.linewidth":0.6,"savefig.facecolor":"white"})
    fig=plt.figure(figsize=(12.2,8.5),layout="constrained")
    gs=fig.add_gridspec(2,2,height_ratios=(1.1,1))
    ax=fig.add_subplot(gs[0,:]); bx=fig.add_subplot(gs[1,0]); cx=fig.add_subplot(gs[1,1])
    t=np.arange(400)*.02
    plotted_min,plotted_max=0.,.6
    for method in ("none","heuristic_gate","oracle"):
        a=np.load(raw/f"trace_gain_070_declared_{method}.npz")
        v=a["velocity"][:,:,0]
        plotted_min=min(plotted_min,float(v.min()));plotted_max=max(plotted_max,float(v.max()))
        ax.plot(t,v.mean(axis=1),color=COLORS[method],label=LABELS[method],lw=1.5)
        ax.fill_between(t,v.min(axis=1),v.max(axis=1),color=COLORS[method],alpha=.08,lw=0)
    ax.step(t,a["command"][:,:,0].mean(axis=1),where="post",color="#111827",ls="--",lw=1.5,label="Forward command")
    ax.axvspan(4,5.5,color="#CBD5E1",alpha=.25,zorder=-10)
    for xx, txt in ((1,"Walk"),(3,"Turn"),(4.75,"Stop"),(6.75,"Resume")):
        ax.text(xx,.965,txt,ha="center",va="top",transform=ax.get_xaxis_transform(),fontsize=10,color="#374151")
    ax.set(xlim=(0,8),ylim=(plotted_min-.04,plotted_max+.08),xlabel="Simulation time (s)",ylabel="Local pelvis forward speed (m/s)",
        title="A  Gain 0.70: extra uncorrected travel includes overspeed and stop drift")
    ax.grid(axis="y");ax.legend(loc="upper left",bbox_to_anchor=(0,-.18),ncol=4,frameon=False)
    phase_names=("turn","stop","resume"); positions=np.arange(3);width=.22
    for j,method in enumerate(("none","heuristic_gate","oracle")):
        cell=next(c for c in gpu["cells"] if c["family"]=="gain_070" and c["method"]==method)
        vals=[next(p for p in cell["phases"] if p["phase"]==phase)["forward_mae_m_s"] for phase in phase_names]
        b=bx.bar(positions+(j-1)*width,vals,width,color=COLORS[method],label=LABELS[method])
        bx.bar_label(b,fmt="%.3f",fontsize=8,padding=2)
    bx.set(xticks=positions,xticklabels=[p.title() for p in phase_names],ylim=(0,.39),ylabel="Mean absolute forward error (m/s)",title="B  Lower error beyond the stop phase")
    bx.grid(axis="y");bx.set_axisbelow(True)
    a=np.load(raw/"trace_gain_070_return_declared_heuristic_gate.npz")
    for i,color in enumerate(("#0479AB","#A21CAF")):
        ret=int(a["ret"][i]); v=np.abs(a["effective"][ret:,i]).max(axis=1)
        cx.plot(np.arange(len(v))*.02,v,color=color,label=f"Scenario {i}",lw=1.2)
    cx.axhline(.01,color="#991B1B",ls="--",lw=1,label="Withdrawal threshold")
    cx.set(xlim=(0,3.75),ylim=(-.002,.13),xlabel="Time since gain restoration (s)",ylabel="Maximum |effective offset| (rad)",title="C  First withdrawal is not permanent release")
    cx.grid(axis="y");cx.legend(frameon=False,fontsize=8,loc="upper right")
    fig.suptitle("S1b audit · GPU S1a command following and restoration",fontsize=16,weight="bold")
    fig.supxlabel("Two paired scenarios per cell; descriptive development results. Shading in A is the two-scenario range, not a confidence interval.",fontsize=9)
    fig.savefig(out/"s1b_gpu_phases.png",dpi=180)
    fig.savefig(out/"s1b_gpu_phases.pdf")
    plt.close(fig)

    fig,axes=plt.subplots(2,2,figsize=(12.2,9.4))
    fig.subplots_adjust(left=.08,right=.98,top=.90,bottom=.23,wspace=.30,hspace=.38)
    methods=("none","oracle","estimated_inverse","heuristic_gate")
    presets=("exact","declared_fast","declared")
    cells={(c["family"],c["telemetry"],c["method"]):c for c in cpu["cells"]}
    width=.18;x=np.arange(3)
    ax=axes[0,0]
    for j,m in enumerate(methods):
        vals=[cells[("gain_055",p,m)]["falls"] for p in presets]
        bars=ax.bar(x+(j-1.5)*width,vals,width,color=COLORS[m],label=LABELS[m])
        for b,v in zip(bars,vals):ax.text(b.get_x()+b.get_width()/2,v+.12,f"{v}/8",ha="center",fontsize=8)
    ax.set(xticks=x,xticklabels=("Exact","Noisy, 0 latency","Noisy, 1–3 ticks"),ylim=(0,9),yticks=(0,2,4,6,8),ylabel="Recorded falls / 8 episodes",title="A  Gain 0.55: gated correction loses recovery")
    ax.grid(axis="y");ax.set_axisbelow(True)
    ax=axes[0,1]
    fams=("gain_070","stale_telemetry","sensor_scale_080");x=np.arange(3)
    for j,m in enumerate(methods):
        vals=[cells[(f,"declared",m)]["mean_postfault_loss"] for f in fams]
        bars=ax.bar(x+(j-1.5)*width,vals,width,color=COLORS[m])
    ax.set(xticks=x,xticklabels=("Gain 0.70","Gain 0.70 + stale","Healthy + scale 0.8"),ylim=(0,.085),ylabel="Post-onset planar loss ((m/s)²)",title="B  Declared telemetry: benefit depends on condition")
    ax.grid(axis="y");ax.set_axisbelow(True)
    ax=axes[1,0];fams=("healthy","sensor_scale_080","sensor_bias","damping_x3");x=np.arange(4)
    for j,m in enumerate(("estimated_inverse","heuristic_gate")):
        vals=[cells[(f,"declared",m)]["mean_harmful_offset_rad"] for f in fams]
        ax.bar(x+(j-.5)*.3,vals,.3,color=COLORS[m])
    ax.set(xticks=x,xticklabels=("Healthy","Scale 0.8","Effort bias","Damping ×3"),ylim=(0,.18),ylabel="Mean unnecessary max-joint offset (rad)",title="C  Sensor miscalibration still triggers intervention")
    ax.grid(axis="y");ax.set_axisbelow(True)
    ax=axes[1,1]
    reason_colors={"apply":"#10B981","residual":"#F59E0B","stale":"#EF4444","dead_band":"#9CA3AF"}
    bottoms=np.zeros(3)
    reason_fracs={}
    for diag in cpu["severe_trace_diagnostics"]:
        counts={k:sum(c["reason_counts"][k] for c in diag["cases"]) for k in reason_colors}
        reason_fracs[diag["telemetry"]]={k:v/sum(counts.values())*100 for k,v in counts.items()}
    for reason,label in (("apply","Apply"),("residual","Residual rejection"),("stale","Age rejection"),("dead_band","Dead band")):
        values=np.array([reason_fracs[p][reason] for p in presets])
        ax.bar(np.arange(3),values,bottom=bottoms,width=.58,color=reason_colors[reason],label=label)
        bottoms+=values
    ax.set(xticks=np.arange(3),xticklabels=("Exact","Noisy, 0 latency","Noisy, 1–3 ticks"),ylim=(0,103),ylabel="First 20 post-onset leg decisions (%)",title="D  Gate mostly withholds during severe-fault transient")
    ax.legend(ncol=2,frameon=False,fontsize=8,loc="upper center",bbox_to_anchor=(.5,-.15))
    fig.suptitle("S1b audit · frozen CPU benchmark limitations",fontsize=16,weight="bold")
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="lower center",bbox_to_anchor=(.5,.025),ncol=4,frameon=False)
    fig.text(.5,.095,"n = 8 paired scenarios per cell; 300-tick development runs. CPU and GPU studies are separate.\nGate-reason counts describe recorded decisions; a causal explanation requires controlled ablations.",fontsize=9,ha="center",va="center")
    fig.savefig(out/"s1b_cpu_limitations.png",dpi=180,bbox_inches="tight")
    fig.savefig(out/"s1b_cpu_limitations.pdf",bbox_inches="tight")
    plt.close(fig)

    # Flat data tables remain convenient for independent plots and manuscript use.
    for filename, records, keys in (
        ("s1b_gpu_cells.csv",gpu["cells"],("family","telemetry","method","n","mean_postfault_loss","mean_progress_m","mean_harmful_offset_rad","falls")),
        ("s1b_cpu_cells.csv",cpu["cells"],("family","telemetry","method","n","mean_postfault_loss","mean_progress_m","mean_harmful_offset_rad","falls"))):
        with (out/filename).open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=keys,extrasaction="ignore");w.writeheader();w.writerows(records)
    phases=[]
    for cell in gpu["cells"]:
        for phase in cell["phases"]:
            phases.append({"family":cell["family"],"telemetry":cell["telemetry"],"method":cell["method"],"n":cell["n"],**phase})
    with (out/"s1b_gpu_phases.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(phases[0]));w.writeheader();w.writerows(phases)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu-results-root",type=Path,required=True)
    p.add_argument("--gpu-audit",type=Path,required=True)
    p.add_argument("--cpu-audit",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();main(a.gpu_results_root,a.gpu_audit,a.cpu_audit,a.out)
