"""Screen the preregistered exact-GGX change against unchanged AR and ARM Kitchen renders."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from _scripts.diagnose_kitchen_relighting import Inputs,render
from _scripts.kitchen_render_comparison import save,sha256
from _scripts.score_window_edit import psnr,srgb


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ("protocol","baseline","candidate","cycles","output"):
        parser.add_argument(arg,type=Path)
    args=parser.parse_args()
    p=json.loads(args.protocol.read_text())
    frame_results = []
    for state in (0,100):
        for frame in p["frames"].values():
            n=p["frame_names"][str(frame)]
            comp=args.cycles/f"f{frame}-s{state}-b7.npz"
            meta=json.loads(comp.with_suffix(".json").read_text())
            if sha256(comp)!=meta["compact_sha256"]:
                raise ValueError(f"Changed Cycles reference {comp}")
            with np.load(comp) as z:
                gt=z["combined"]
            inputs=Inputs()
            row={"frame":frame,"state":state}
            checksums={}
            for label,base,model in (("ar",args.baseline,"ar"),("arm",args.baseline,"arm"),("candidate",args.candidate,"arm")):
                dest=base/f"{model}-s{state}-n64-seed0"
                receipt=json.loads((dest/"hdr-render.json").read_text())
                if (receipt.get("exact_ggx",False)!=(label=="candidate") or
                    receipt["seed"]!=0 or receipt["spp"]!=64 or frame not in receipt["frames"]):
                    raise ValueError(f"Incorrect candidate setup {dest}")
                checksums[label]=receipt["model_sha256"]
                x=render(inputs,dest,n,64)
                row[label]={mode:float(np.abs(x[mode]-gt).mean(dtype=np.float64)) for mode in ("noisy","denoised")}
                row[label]["denoised_psnr"]=psnr((srgb(x["denoised"])-srgb(gt))**2,np.ones(gt.shape[:2],bool))
            if checksums["arm"]!=checksums["candidate"]:
                raise ValueError("Candidate changed model")
            frame_results.append(row)
    summary={}
    for state in (0,100):
        selected=[r for r in frame_results if r["state"]==state]
        mean={m:{f:float(np.mean([r[m][f] for r in selected])) for f in ("noisy","denoised","denoised_psnr")}
              for m in ("ar","arm","candidate")}
        summary[str(state)]=dict(means=mean,psnr_delta=mean["candidate"]["denoised_psnr"]-mean["arm"]["denoised_psnr"])
    m=summary["0"]["means"]
    nominal_increase=m["arm"]["denoised"]-m["ar"]["denoised"]
    recovered=(m["arm"]["denoised"]-m["candidate"]["denoised"])/nominal_increase if nominal_increase>0 else None
    gates=dict(half_positive_mae_recovered=recovered is not None and recovered>=.5,
               s0_psnr=summary["0"]["psnr_delta"]>=-.2,s100_psnr=summary["100"]["psnr_delta"]>=-.2)
    save(args.output,dict(protocol_sha256=sha256(args.protocol),frames=frame_results,summary=summary,
        fraction_recovered=recovered,gates=gates,confirmation_required=all(gates.values())))


if __name__=="__main__":
    main()
