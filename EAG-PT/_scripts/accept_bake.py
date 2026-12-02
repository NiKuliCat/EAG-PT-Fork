"""Launch each locked timing worker from a CPU-only supervisor on an idle GPU."""
import argparse
from pathlib import Path
import subprocess
import sys

from _scripts.run_metal_studio import execute


def main():
    if sys.argv[1:2] not in (["score"], ["teachers"]):
        from _scripts.bake_acceptance_worker import main as worker
        return worker()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("score","teachers"))
    p.add_argument("--scene",choices=("kitchen","metal-studio"),required=True)
    p.add_argument("--baseline",type=Path,required=True)
    p.add_argument("--run",type=Path,required=True)
    args = p.parse_args()
    run = args.run.resolve()/args.scene
    base = [sys.executable,"-u","-m","_scripts.accept_bake"]
    flags = ["--scene",args.scene,"--baseline",args.baseline.resolve(),"--run",args.run.resolve()]
    if args.mode=="teachers":
        execute(run,run/"fresh64",["teachers.json","receipt.json"],lambda out:base+["generate",*flags,"--out",out])
        return
    for arm in ("baseline","candidate"):
        active = subprocess.check_output(["nvidia-smi","--query-compute-apps=pid","--format=csv,noheader"],text=True)
        if active.strip():
            raise RuntimeError(f"Timing requires an idle GPU. Compute PIDs: {active.strip()}")
        execute(run,run/("fresh-"+arm),["evaluation.json","receipt.json"],lambda out:
                base+["evaluate",*flags,"--arm",arm,"--out",out])


if __name__=="__main__":
    main()
