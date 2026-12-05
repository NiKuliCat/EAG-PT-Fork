"""Check 16-SPP latency/quality on the disjoint complement and on all historical test views."""
import argparse
from pathlib import Path
import subprocess

import numpy as np

from _scripts.diagnose_kitchen_relighting import Inputs, RGB
from _scripts.kitchen_render_comparison import sha256, save
from _scripts.metal_studio_score import rendered
from _scripts.run_baking_quality import read
from _scripts.score_paper_cost import ARMS, target, regions, pooled
from _scripts.score_real_scene_transfer import assess

METRICS=("seconds","linear_mae","psnr","lpips","hdr_flip")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("baseline","run","output"):p.add_argument("--"+k,type=Path,required=True)
    args=p.parse_args()
    root,old,out=args.run.resolve(),args.baseline.resolve(),args.output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    pilot=read(root/"report/timed-per-view.json")
    rows,summary,pairs={},{},{}
    for scene in ("kitchen","livingroom","lectureroom"):
        real=scene=="lectureroom"
        base=old/("benchmark-"+scene)
        split=None if real else read(base/"split.json")
        full=set(read((base/"A/b0/spp64/C" if real else base/"b0/spp64/B")/"receipt.json")["frames"])
        samples=Inputs()
        rows[scene]={}; summary[scene]={}; pairs[scene]={}
        for arm in ARMS:
            f=root/"confirmation"/scene/arm
            rec=read(f/"timing.json")
            pilot_rec=read(root/scene/arm/"timing.json")
            if (not rec["confirmation"] or any(rec[k]!=pilot_rec[k] for k in ("model","split","native","registered","device"))
                    or len(rec["rows"])!=len(rec["names"]) or set(rec["names"])!=full-set(pilot_rec["names"])):
                raise ValueError(f"Unmatched confirmation {scene}/{arm}")
            group=dict(pilot[scene][arm+"/16"])
            for t in rec["rows"]:
                n=t["name"]
                if n in group or t["spp"]!=16 or t["repeat"]!=0 or t["seconds"]<=0:
                    raise ValueError(f"Invalid timing sample {n}")
                b,mask=target(n,scene,old,split,samples)
                a=samples.exr(rendered(f,n,16,"denoised"),RGB)
                noisy=samples.exr(rendered(f,n,16,"noisy"),RGB)
                group[n]=dict(**assess(a,b,True),noisy_mae=float(np.abs(noisy-b).mean(dtype=np.float64)),
                              regions=regions(a,b,mask),raw_seconds=[t["seconds"]],seconds=t["seconds"])
            if set(group)!=full: raise ValueError("Incomplete group")
            rows[scene][arm]=group
            for label,names in (("confirmation",rec["names"]),("all",sorted(full))):
                summary[scene].setdefault(label,{})[arm]={k:float(np.mean([group[n][k] for n in names])) for k in METRICS}
                summary[scene][label][arm]["regions"]=pooled({n:group[n]["regions"] for n in names})
        for label,names in (("confirmation",sorted(full-set(pilot_rec["names"]))),("all",sorted(full))):
            rng=np.random.default_rng(1205)
            ix=rng.integers(len(names),size=(5000,len(names)))
            comparison={}
            for arm,control in (("rgb_arm","b0"),("rgb_arm","rgb_lambert"),("rgb_arm_rr","rgb_arm"),("rgb_arm_rr","b0")):
                a,b=[[rows[scene][v][n] for n in names] for v in (arm,control)]
                record={}
                for k in METRICS:
                    delta=np.array([x[k]-y[k] for x,y in zip(a,b)])
                    record[k]=dict(mean=float(delta.mean()),ci95=np.percentile(delta[ix].mean(1),[2.5,97.5]).tolist())
                ta,tb=[np.array([x["seconds"] for x in group]) for group in (a,b)]
                record["speedup"]=float(tb.mean()/ta.mean())
                record["speedup_ci95"]=np.percentile(tb[ix].mean(1)/ta[ix].mean(1),[2.5,97.5]).tolist()
                record["quality_wins"]=sum(x["linear_mae"]<y["linear_mae"] for x,y in zip(a,b))
                record["faster_and_mean_quality_at_least_equal"]=bool(record["seconds"]["mean"]<0 and record["linear_mae"]["mean"]<=0)
                comparison[arm+"-"+control]=record
            pairs[scene][label]=dict(count=len(names),pairs=comparison)
    save(out/"per-view.json",rows)
    save(out/"completed.json",dict(summary=summary,paired=pairs,commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                                   protocol=sha256(root/"confirmation/protocol.json"),pilot=sha256(root/"report/results.json")))


if __name__=="__main__": main()
