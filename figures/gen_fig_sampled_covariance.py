"""All seven finite-sample covariance cases, in report or printed-paper layout."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, NullLocator
import numpy as np
import pandas as pd

from fig_style import FT,FT_QUALITY,END,RZP,LBFGS,apply_style


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--q",type=int,default=1024)
    parser.add_argument("--paper",action="store_true",help="5.5-inch main-text layout with print-sized labels")
    args=parser.parse_args()
    file=args.results/"trajectory.csv"
    df=pd.read_csv(file)
    methods=[("ft_retune","FT retuned",FT,"-"),("ft_quality","FT reuse",FT_QUALITY,"--"),
             ("endpoint_retune","Tuned endpoint (ours)",END,"-"),
             ("rzp_original","RZP, limited m",RZP,":"),("lbfgs_native","Native L-BFGS",LBFGS,"-.")]
    titles={"two_head_n128":"Two population spikes, n=128",
            "two_head_n512":"Two population spikes, n=512",
            "spread_head_n128":"12 spread head modes, n=128",
            "spread_head_n512":"12 spread head modes, n=512",
            "spread_head_noise_n128":"12 head modes + response noise",
            "polynomial_head_n128":"Polynomial covariance, n=128",
            "multibulk_n128":"Sampled multibulk control, n=128"}
    apply_style()
    plt.rcParams.update({"font.size":9,"axes.titlesize":10,"axes.labelsize":9,"legend.fontsize":9,
                         "xtick.labelsize":8,"ytick.labelsize":8})
    if args.paper:
        plt.rcParams.update({"font.size":7.5,"axes.titlesize":7.5,"axes.labelsize":7.5,
                             "legend.fontsize":7.2,"xtick.labelsize":7.2,"ytick.labelsize":7.2})
        fig,axes=plt.subplots(2,4,figsize=(5.5,3.25))
        fig.subplots_adjust(left=.092,right=.992,bottom=.255,top=.89,wspace=.20,hspace=.62)
        titles=dict(zip(titles,["(a) Two spikes\n$n=128$","(b) Two spikes\n$n=512$",
            "(c) Spread head\n$n=128$","(d) Spread head\n$n=512$",
            "(e) Noisy head\n$n=128$","(f) Polynomial\n$n=128$","(g) Multibulk\n$n=128$"]))
    else:
        fig,axes=plt.subplots(2,4,figsize=(12,6.1),layout="constrained")
    handles=[]
    for panel,(ax,(case,title)) in enumerate(zip(axes.flat,titles.items())):
        for method_index,(arm,label,color,style) in enumerate(methods):
            block=df[(df.case==case)&(df.arm==arm)&(df.workers==(0 if arm=="lbfgs_native" else args.q))]
            max_round=int(block.iteration.max())
            grid=np.arange(max_round+1)
            values=[]
            for _,run in block.groupby("rep"):
                run=run.sort_values("iteration")
                # Last accepted state held only for visualization after a solver stops.
                values.append(np.interp(grid,run.iteration,run.evaluator_relative_gap))
            a=np.asarray(values)
            mark={} if not args.paper else dict(marker=("o","D","^","v","x")[method_index],
                markevery=max(1,len(grid)//4),markersize=2.3,markeredgewidth=.55)
            line,=ax.semilogy(grid,a.mean(axis=0),color=color,linestyle=style,label=label,**mark)
            ax.fill_between(grid,np.maximum(a.min(axis=0),1e-12),a.max(axis=0),color=color,alpha=.10)
            if case==next(iter(titles)):
                handles.append(line)
        ax.axhline(1e-4,color="#888888",linestyle=":",linewidth=.8)
        ax.set_title(title)
        if args.paper:
            ax.xaxis.set_major_locator(MaxNLocator(nbins=3,integer=True))
            ax.set_yticks([1.,1e-2,1e-4])
            ax.yaxis.set_minor_locator(NullLocator())
            if panel%4:
                ax.tick_params(labelleft=False)
            ax.tick_params(pad=1.5,length=2.)
        else:
            ax.set_xlabel("Accepted iterations")
            ax.set_ylabel("Relative empirical objective gap")
        ax.set_ylim(1e-5,1.2)
    axes.flat[-1].axis("off")
    if args.paper:
        fig.text(.009,.58,"Relative empirical objective gap",rotation=90,ha="left",va="center",fontsize=7.5)
        fig.text(.54,.145,"Accepted outer iterations",ha="center",fontsize=7.5)
        fig.legend(handles=handles,loc="lower center",ncol=3,frameon=False,
            bbox_to_anchor=(.52,.012),handlelength=2.,columnspacing=1.,handletextpad=.5)
        axes.flat[-1].text(.5,.50,"$d=128$, $m=16$\n$q="+str(args.q)+"$, $\\lambda=0.01$\n3 paired seeds",
            ha="center",va="center",transform=axes.flat[-1].transAxes,fontsize=7.5,linespacing=1.5)
    else:
        axes.flat[-1].legend(handles=handles,loc="center",frameon=False)
        axes.flat[-1].text(.5,.08,"d=128, m=16, q="+str(args.q)+"\n3 paired seeds; shaded min–max\nAll seven prespecified cases",
                            ha="center",va="bottom",transform=axes.flat[-1].transAxes,fontsize=10)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(args.output.with_suffix(".pdf"),bbox_inches=None if args.paper else "tight")
    fig.savefig(args.output.with_suffix(".png"),dpi=300,bbox_inches=None if args.paper else "tight")
    plt.close(fig)
    provenance=dict(input=str(file.resolve()),sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),q=args.q,paper_layout=args.paper,
        scope="All seven cases; means/min-max; last accepted value held only for plotting after stopping")
    args.output.with_suffix(".json").write_text(json.dumps(provenance,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
