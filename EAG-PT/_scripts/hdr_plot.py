"""Export per-view signed MAE changes and A8 minus Cycles residuals in linear radiance."""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import SymLogNorm
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _scripts.diagnose_kitchen_relighting import Inputs, render, LUMA
from _scripts.score_window_edit import srgb


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("protocol","renders","cycles","output"):
        parser.add_argument(arg,type=Path)
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text())
    args.output.mkdir(parents=True,exist_ok=True)
    for frame in protocol["frames"].values():
        name = protocol["frame_names"][str(frame)]
        spp = 1024 if frame in protocol["high_spp_frames"] else 64
        fig,axes = plt.subplots(2,5,figsize=(16,5.1),layout="constrained")
        imgs = []
        for row,state in enumerate((0,100)):
            inp = Inputs()
            ar,arm = [render(inp,args.renders/f"{m}-s{state}-n{spp}-seed0",name,spp) for m in ("ar","arm")]
            with np.load(args.cycles/f"f{frame}-s{state}-b7.npz") as ref:
                rgb = ref["combined"]
                axes[row,0].imshow(srgb(rgb))
                delta = np.abs(arm["denoised"]-rgb).mean(-1)-np.abs(ar["denoised"]-rgb).mean(-1)
                maps = [delta] + [(arm[k]-ref[k])@LUMA for k in ("emission","direct","indirect")]
                for col,pixels in enumerate(maps,1):
                    imgs.append(axes[row,col].imshow(pixels,cmap="RdBu_r",norm=SymLogNorm(linthresh=.01,vmin=-4,vmax=4)))
            axes[row,0].set_ylabel(f"S{state}")
        for col,title in enumerate(("Cycles reference","ARM − AR |RGB error|","ARM emission bias","ARM direct bias","ARM indirect bias")):
            axes[0,col].set_title(title)
        for ax in axes.flat:
            ax.set_xticks([])
            ax.set_yticks([])
        fig.colorbar(imgs[0],ax=axes[:,1:].ravel(),label="Linear radiance",fraction=.025)
        fig.suptitle(f"Kitchen camera {frame} · {spp} A8 samples · 1024 Cycles samples · 7 bounces")
        fig.savefig(args.output/f"f{frame}-hdr.png",dpi=120)
        plt.close(fig)


if __name__=="__main__":
    main()
