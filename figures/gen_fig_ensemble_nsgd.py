"""Frozen-filter crossover figures; hashes checked, no simulation or selection.

Two figures from the same saved campaign: the three-source crossover (older manuscript copy) and the
crossover against the prediction of the finite-worker theorem, (R + w/q)/(1 + w/q), evaluated at the
independently estimated moments.
"""
from pathlib import Path
import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results/ensemble_nsgd_moments_20260913_pilot_v1"
DEST = ROOT / "figures/ensemble_nsgd_20260913"
METHODS = [("ft", "FT, pilot-selected", "#D55E00", "o"),
           ("endpoint_guarded", "stable endpoint, pilot-selected", "#0072B2", "s"),
           ("endpoint_positive", "positive-shift endpoint, pilot-selected", "#009E73", "^")]


def three_sources(rays, moments):
    fig, axes = plt.subplots(1,3,figsize=(5.5,2.5))
    sources = [("head", "(a) above the fold (log y)"),
               ("gradient_isotropic", "(b) isotropic gradient"), ("below", "(c) below the fold")]
    for ax,(source,title) in zip(axes,sources):
        for family,label,color,marker in METHODS:
            rows=rays[(rays.source==source)&(rays.family==family)].sort_values("q")
            ax.plot(rows.q,rows.ray_loss_mean,color=color,marker=marker,markersize=3,label=label)
            ax.fill_between(rows.q,rows.ray_loss_ci95_low.clip(lower=.003),
                            rows.ray_loss_ci95_high.clip(upper=1.),color=color,alpha=.12,linewidth=0)
            rinf=float(moments[(moments.source==source)&(moments.family==family)].iloc[0].rinf_diagonal_mean)
            if family != "endpoint_positive":
                ax.axhline(rinf,color=color,ls=":",lw=1)
        ax.set_xscale("log",base=4)
        ax.set_xticks([1,16,256,1024],["1","16","256","1024"])
        ax.tick_params(axis="x",labelsize=7)
        ax.set_xlabel("workers $q$")
        ax.set_title(title)
        if source=="head":
            ax.set_yscale("log")
            ax.set_ylim(.004,1.08)
            ax.set_ylabel("one-step ray loss")
        else:
            ax.set_ylim(.35,1.025)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="lower center",ncol=3,bbox_to_anchor=(.53,-.005))
    fig.subplots_adjust(left=.11,right=.99,top=.89,bottom=.28,wspace=.38)
    return fig


def prediction(rays, moments):
    """Measured ray loss against (R + w/q)/(1 + w/q) at the moments of a disjoint worker pool."""
    fig, axes = plt.subplots(1,2,figsize=(5.5,2.55))
    sources = [("head", "(a) source above the fold"), ("below", "(b) source below the fold")]
    qq = np.geomspace(1, 1024, 300)
    for ax,(source,title) in zip(axes,sources):
        pars = {}
        for family,label,color,marker in METHODS[:2]:
            rows=rays[(rays.source==source)&(rays.family==family)].sort_values("q")
            row=moments[(moments.source==source)&(moments.family==family)].iloc[0]
            r,w=float(row.rinf_diagonal_mean),float(row.omega_mean)
            pars[family]=(r,w)
            ax.plot(qq,(r+w/qq)/(1+w/qq),color=color,lw=1.2,label=label.split(",")[0]+", predicted from moments")
            ax.plot(rows.q,rows.ray_loss_mean,color=color,marker=marker,markersize=4,lw=0,
                    markerfacecolor="white",markeredgewidth=1.1,label=label.split(",")[0]+", measured")
            ax.fill_between(rows.q,rows.ray_loss_ci95_low.clip(lower=.003),
                            rows.ray_loss_ci95_high.clip(upper=1.),color=color,alpha=.12,linewidth=0)
            ax.axhline(r,color=color,ls=":",lw=1)
        (r1,w1),(r2,w2)=pars["ft"],pars["endpoint_guarded"]
        crossing=(w1*(1-r2)-w2*(1-r1))/(r2-r1)
        ax.axvline(crossing,color="0.35",ls="--",lw=.8)
        left=crossing>100   # keep the label inside the axes
        ax.annotate(f"predicted\ncrossing\n$q^*={crossing:.0f}$",xy=(crossing,1.0),xycoords=("data","axes fraction"),
                    xytext=(-4 if left else 4,-3),textcoords="offset points",va="top",ha="right" if left else "left",
                    fontsize=6.5,color="0.25")
        ax.set_xscale("log",base=4)
        ax.set_xticks([1,4,16,64,256,1024],["1","4","16","64","256","1024"])
        ax.tick_params(axis="x",labelsize=7)
        ax.set_xlabel("workers $q$")
        ax.set_title(title,loc="left")
        if source=="head":
            ax.set_yscale("log")
            ax.set_ylim(.004,1.3)
            ax.set_ylabel("one-step ray loss")
        else:
            ax.set_ylim(.35,1.03)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="lower center",ncol=2,bbox_to_anchor=(.53,-.005),columnspacing=1.4)
    fig.subplots_adjust(left=.10,right=.99,top=.90,bottom=.33,wspace=.22)
    return fig


def main():
    receipt = json.loads((BASE / "artifact_hashes.json").read_text("utf-8"))
    for name in ["ray_summary.csv", "moment_summary.csv"]:
        assert hashlib.sha256((BASE / name).read_bytes()).hexdigest() == receipt[name]
    rays = pd.read_csv(BASE / "ray_summary.csv")
    moments = pd.read_csv(BASE / "moment_summary.csv")
    plt.rcParams.update({"font.family":"serif", "font.serif":["Times New Roman", "DejaVu Serif"],
                        "font.size":8, "axes.titlesize":9, "axes.labelsize":8,
                        "legend.fontsize":7, "legend.frameon":False,
                        "axes.spines.top":False, "axes.spines.right":False,
                        "axes.grid":True, "grid.alpha":.2, "lines.linewidth":1.5,
                        "pdf.fonttype":42, "ps.fonttype":42})
    DEST.mkdir(parents=True,exist_ok=True)
    outputs=[]
    for stem,fig in (("fig_frozen_crossover",three_sources(rays,moments)),
                     ("fig_crossover_prediction",prediction(rays,moments))):
        for ext in ["pdf","png"]:
            path=DEST/f"{stem}.{ext}"
            fig.savefig(path,dpi=300,bbox_inches="tight")
            outputs.append(path)
        plt.close(fig)
    report={"inputs":{name:receipt[name] for name in ["ray_summary.csv","moment_summary.csv"]},
            "outputs":{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in outputs},
            "script_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "bands":"95% t intervals across five independent replications; four pools averaged within replication",
            "dotted_lines":"Gaussian-sign projected 4096-worker plug-in mean losses, not exact population limits",
            "prediction":"(R + w/q)/(1 + w/q) with R the dotted plug-in mean loss and w the normalized worker variance, "
                         "both from the moment pool, which is disjoint from the pilot and assessment pools"}
    (DEST/"provenance.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(DEST)


if __name__=="__main__":
    main()
