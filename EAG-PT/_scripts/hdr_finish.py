"""Finish the paired HDR matrix, conditionally run the registered repair, and publish the decision."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from _scripts.hdr_freeze import freeze
from _scripts.kitchen_render_comparison import sha256


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("--dataset",type=Path,default=Path("_output/kitchen-metallic-v1-dataset"))
    p.add_argument("--protocol",type=Path,default=Path("_docs/hdr_protocol.json"))
    p.add_argument("--renderer-pid",type=int)
    p.add_argument("--exact-sha256",help="Digest recorded when the candidate's default-off test passed")
    args=p.parse_args()
    root=args.run
    protocol=read(args.protocol)
    renders,cycles=root/"renders",root/"cycles"
    expected=[renders/f"{m}-s{l}-n{n}-seed{s}"/"hdr-render.json" for m in ("ar","arm") for l in (0,100)
              for n,s in ((64,0),(1024,0),(1024,19))]
    refs=[cycles/f"f{i}-s{l}-b{b}.json" for b,ids in ((7,protocol["frames"].values()),(17,protocol["high_spp_frames"]))
          for i in ids for l in (0,100)]
    last_count=None
    while True:
        counts=(sum(f.is_file() for f in expected),sum(f.is_file() for f in refs))
        if counts!=last_count:
            print("HDR ready cells/references",counts,flush=True)
            last_count=counts
        if counts==(len(expected),len(refs)):
            break
        if counts[0]<len(expected) and args.renderer_pid and not Path(f"/proc/{args.renderer_pid}").exists():
            raise RuntimeError("Native render process ended before all twelve receipts were published")
        time.sleep(30)
    def call(script,*rest,env=None):
        cmd=[sys.executable,"-u","-m","_scripts."+script,*map(str,rest)]
        print("RUN",cmd,flush=True)
        subprocess.run(cmd,check=True,env=env)
    attr=root/"hdr-attribution.json"
    if not attr.exists():
        call("hdr_score",args.protocol,args.dataset,renders,cycles,root/"hdr-archive.json",attr)
    if read(attr)["diagnosis"]["single_factor_followup_required"]:
        env=os.environ.copy()
        exact=root/"exact-tracer"
        native,=exact.glob("eag_pt_tracer_optix*.so")
        if args.exact_sha256 and sha256(native)!=args.exact_sha256:
            raise ValueError("Unverified exact-GGX device library")
        env["PYTHONPATH"]=os.pathsep.join((str(exact.resolve()),env.get("PYTHONPATH","")))
        candidate=root/"candidate"
        result=root/"candidate-score.json"
        if not result.exists():
            call("hdr_render",args.protocol,args.dataset,candidate,"--only-spp",64,"--exact-ggx",env=env)
            call("hdr_candidate",args.protocol,renders,candidate,cycles,result)
        if read(result)["confirmation_required"] and not (root/"confirmation-score.json").exists():
            target=root/"confirmation-camera"
            print("Candidate passed; waiting for the preregistered new-camera Cycles references.",flush=True)
            while not all((target/"cycles"/f"f0-s{state}-b7.json").exists() for state in (0,100)):
                time.sleep(30)
            call("hdr_confirmation","evaluate",target/"transforms.json",target/"cycles",root,env=env)
    freeze(root)
    if not all((root/"figures"/f"f{i}-hdr.png").is_file() for i in protocol["frames"].values()):
        call("hdr_plot",args.protocol,renders,cycles,root/"figures")
    print("HDR_FROZEN",read(root/"freeze.json"),flush=True)


if __name__=="__main__":
    main()
