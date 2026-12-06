"""Publication-style static figures from measured CSV; matplotlib + numpy."""
import os
from pathlib import Path
import sys
import tempfile

os.environ.setdefault("MPLCONFIGDIR",str(Path(tempfile.gettempdir())/"ece382n_mpl_cache"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np

from analyze_results import category, mean_util, read_rows


def plot(path):
    path = Path(path)
    out = path.parent
    rows = read_rows(path)
    lookup = {(r["M"],r["K"],r["N"]):r for r in rows}
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,
                         "axes.spines.top":False,"axes.spines.right":False,
                         "figure.dpi":130,"savefig.dpi":180})
    saved = []

    def save(fig,name):
        fig.savefig(out/name,bbox_inches="tight",facecolor="white")
        plt.close(fig)
        saved.append(name)

    fig,axes = plt.subplots(1,3,figsize=(15,5),layout="constrained",sharey=True)
    for ax,k in zip(axes,[64,256,768]):
        grid = np.array([[100*lookup[m,k,n]["mac_utilization"] for n in range(1,129)]
                         for m in range(1,129)])
        im = ax.imshow(grid,origin="lower",extent=(.5,128.5,.5,128.5),
                       vmin=0,vmax=100,cmap="viridis",interpolation="nearest",aspect="equal")
        ax.axvline(64.5,color="white",ls="--",lw=1.3)
        ax.axhline(64.5,color="white",ls=":",lw=1)
        ax.set(title=f"K = {k}",xlabel="N (spatial columns)",xticks=[1,32,64,96,128],yticks=[1,32,64,96,128])
    axes[0].set_ylabel("M (stream length; wave limit 128)")
    fig.colorbar(im,ax=axes,shrink=.8,label="Overall PE utilization (%)")
    fig.suptitle("Fixed 64×64: exhaustive M,N = 1…128\nDashed N=64/65 boundary; dotted M=64 is only a reference",fontsize=13)
    save(fig,"utilization_heatmap_64x64.png")

    fig,axes = plt.subplots(1,2,figsize=(13,4.8),layout="constrained")
    for ax in axes:
        for index,k in enumerate([64,128,256,512,768,1024]):
            subset = sorted([r for r in category(rows,"square") if r["K"]==k],key=lambda r:r["M"])
            ax.plot([r['M'] for r in subset],[100*r['mac_utilization'] for r in subset],
                    label=f"K={k}",lw=1.2,alpha=.65,ls=['-','--',':','-.','--',':'][index],
                    marker='o' if index==0 else None,ms=3)
        for boundary in range(64,1025,64):
            ax.axvline(boundary,color="#87929c",alpha=.22,lw=.7)
        ax.set(xlabel="Square dimension M = N",ylabel="Overall PE utilization (%)",ylim=(0,45))
        ax.grid(axis='y',alpha=.2)
    axes[0].set(xlim=(0,1028),title="Full range; all six K curves overlap")
    axes[1].set(xlim=(48,270),title="Boundary detail (measured points joined)")
    axes[0].legend(ncol=2,fontsize=8)
    fig.suptitle("Square GEMMs: alignment helps, but serial-wave overhead remains")
    save(fig,"utilization_vs_dimension_64x64.png")

    realistic = category(rows,"realistic")
    realistic.sort(key=lambda r:(r["labels"].split('-')[0],r["M"],r["K"],r["N"]))
    fig,ax = plt.subplots(figsize=(12,9),layout="constrained")
    values = [100*r['mac_utilization'] for r in realistic]
    labels = [f"{r['labels']}  ({r['M']}, {r['K']}, {r['N']})" for r in realistic]
    colors = ["#24788c" if 'CNN' in r['labels'] else '#6951a5' if 'ViT' in r['labels'] else '#c07a26' for r in realistic]
    bars = ax.barh(labels,values,color=colors)
    ax.bar_label(bars,fmt="%.2f%%",padding=3,fontsize=8)
    ax.invert_yaxis()
    ax.set(xlim=(0,50),xlabel="Overall PE utilization (%)",
           title="Representative DNN-inspired GEMMs\nLabels show (M, K, N); shapes are not exact network specifications")
    ax.grid(axis='x',alpha=.2)
    save(fig,"representative_gemm_comparison_64x64.png")

    names = ['square','skinny','wide','irregular','realistic']
    subsets = [category(rows,name) for name in names]
    means = [mean_util(subset) for subset in subsets]
    fig,ax = plt.subplots(figsize=(10,5),layout="constrained")
    positions = np.arange(len(names))
    bars = ax.bar(positions,means,color=['#24788c','#d18c29','#a85f72','#6951a5','#55956d'],width=.65)
    ax.bar_label(bars,fmt="%.2f%%",padding=3)
    ax.set(xticks=positions,xticklabels=[f"{name}\nn={len(subset)}" for name,subset in zip(names,subsets)],
           ylabel="Mean overall PE utilization (%)",ylim=(0,45),
           title="Shape categories: unweighted mean per unique GEMM\nCategories can overlap; averages depend on the selected workloads")
    ax.grid(axis='y',alpha=.2)
    save(fig,"shape_categories_64x64.png")

    util = np.array([100*r['mac_utilization'] for r in rows])
    mac_log = np.log10([r['useful_macs'] for r in rows])
    fig,axes = plt.subplots(1,3,figsize=(16,5),layout="constrained")
    for ax,field,title in zip(axes,['cycles','execution_cycles','cycles_per_mac'],
                              ['Total cycles (includes preload)','Execution cycles (fill/drain included)',
                               'Cycles per MAC (metric identity)']):
        sc = ax.scatter(util,[r[field] for r in rows],c=mac_log,cmap='plasma',s=3,alpha=.45,rasterized=True)
        ax.set(yscale='log',xlabel='Overall PE utilization (%)',ylabel=title,title=title)
        ax.grid(alpha=.15)
    fig.colorbar(sc,ax=axes,label='log10(useful MACs)',shrink=.8)
    fig.suptitle("Utilization is throughput efficiency, not absolute job latency\nGEMMs have different work counts; right panel is not independent evidence")
    save(fig,"cycles_vs_utilization_64x64.png")

    fig,axes = plt.subplots(1,3,figsize=(14,4.5),layout="constrained")
    experiments = [([63,64,65,127,128,129,191,192,193,255,256,257],lambda d:(128,64,d),"N",64),
                   ([63,64,65,127,128,129,191,192,193,255,256,257],lambda d:(d,64,64),"M",128),
                   ([1,2,4,8,16,31,32,33,48,63,64,65,96,127,128,129,191,192,193,255,256,257],lambda d:(128,d,64),"K",64)]
    for ax,(dims,key,name,period) in zip(axes,experiments):
        ax.plot(dims,[100*lookup[key(d)]['mac_utilization'] for d in dims],'-o',ms=4,color='#24788c')
        for boundary in range(period,257,period):
            ax.axvline(boundary,color='gray',ls='--',alpha=.4)
        ax.set(xlabel=f'{name} (other dimensions fixed)',ylabel='Overall utilization (%)',ylim=(0,45),
               title=f'{name} boundary sweep; period {period}')
        ax.grid(axis='y',alpha=.2)
    fig.suptitle('Different dimensions have different roles: K/N spatial, M temporal')
    save(fig,"axis_boundary_comparison_64x64.png")
    (out/"plots.txt").write_text("\n".join(saved)+"\n",encoding="utf-8")
    print("Saved plots: "+", ".join(saved),flush=True)


if __name__ == '__main__':
    plot(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1]/'results/baseline64/gemm_utilization_64x64.csv')
