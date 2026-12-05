"""Resume the preregistered renderer-only comparison. Each process gets the GPU to itself."""
import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys

from _scripts.run_baking_quality import freeze
from _scripts.run_metal_studio import execute, frozen_transport
from _scripts.kitchen_render_comparison import sha256


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("baseline","run"): p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--confirmation",action="store_true")
    args=p.parse_args()
    root,old=args.run.resolve(),args.baseline.resolve()
    if root.is_relative_to(old) or old.is_relative_to(root): raise ValueError("Separate output required")
    if sha256(old/"completed.json")!="e2d3bf53d8ab07eac41bde949c28155ffa069937ada477444fd808e292a48179":
        raise ValueError("Baseline changed")
    root.mkdir(parents=True,exist_ok=True)
    with (root/"runner.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        frozen_transport(root,old/"kitchen-hdr/freeze.json")
        os.environ["EAG_PT_PATH_SEED"]="0"
        arms=["b0","rgb_lambert","rgb_arm","rgb_arm_rr"]
        design=dict(arms=arms,spp=[4,16,64],samples="4 equally spaced test indices, two timed passes",
               threshold="mean 64-SPP baseline denoised linear MAE; fastest measured qualifying budget, no extrapolation",
               boundary="resident model and BVH, synchronized ray generation to denoised image, excludes file IO",
               repeats="same native seed; timing repeats, not independent noise trials")
        if args.confirmation:
            design.update(spp=[16],samples="all remaining historical cameras, one timed pass per arm",
                          threshold="paired seconds and HDR MAE; strict mean non-increase for equal quality",
                          repeats="one pass per remaining camera, no repeated pilot cameras")
        freeze(root/"protocol.json",design)
        for i,scene in enumerate(("kitchen","livingroom","lectureroom")):
            for arm in (list(reversed(arms[i:]+arms[:i])) if args.confirmation else arms[i:]+arms[:i]):
                if subprocess.check_output(["nvidia-smi","--query-compute-apps=pid","--format=csv,noheader"],text=True).strip():
                    raise RuntimeError("GPU busy")
                execute(root,root/scene/arm,["timing.json"],lambda out:[sys.executable,"-u","-m","_scripts.paper_render_cost",
                        "--scene",scene,"--arm",arm,"--baseline",old,"--output",out,*(["--confirmation"] if args.confirmation else [])])


if __name__=="__main__":
    main()
