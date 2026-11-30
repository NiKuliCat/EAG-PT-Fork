"""Run the registered two-light published synthetic-scene comparisons using restartable attempts."""
import argparse
import os
from pathlib import Path
import sys

from _scripts.kitchen_render_comparison import save,sha256
from _scripts.metal_studio_fit import read
from _scripts.run_metal_studio import execute,frozen_transport
from _scripts.synthetic_transfer import SCENES,VARIANTS,legacy,prepare


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scene",choices=SCENES,required=True)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--bundle",type=Path,default=Path("_output/roadmap-v1/official-b0"))
    p.add_argument("--phase",choices=("prepare","fit","render64","render1024","score","all"),required=True)
    p.add_argument("--stage2-decision",type=Path)
    p.add_argument("--transport-decision",type=Path)
    args=p.parse_args()
    scene,run=args.scene,args.run.resolve()
    spec=SCENES[scene]
    prepare(scene,run)
    base=[sys.executable,"-m","_scripts.synthetic_transfer","--scene",scene,"--run",run]
    # These edited assets depend only on the published supervised PLY and verified emitter geometry.
    # Produce them without opening future holdout images; baking can read the same frozen bytes.
    for light in ("A","B"):
        execute(run,run/"aov_pbr/edited"/light,["receipt.json","edited.ply"],lambda out:
                base+["--mode","edit","--light",light,"--variant","aov_pbr","--checkpoint",spec["aov"],"--output",out])
    if args.phase=="prepare":
        return
    if args.stage2_decision is None or not args.stage2_decision.is_file() or args.transport_decision is None:
        p.error("Recorded Stage 2 and Kitchen transport decisions required for the formal benchmark")
    measured=read(args.stage2_decision)
    stage2=args.stage2_decision.parent.parent
    lock=stage2/"frozen/lock.json"
    transport=stage2/"transport-decision.json"
    if (measured.get("spp")!=64 or measured.get("frames")!=read(lock)["test"] or
            measured.get("lock_sha256")!=sha256(lock) or read(lock)["transport_sha256"]!=sha256(transport) or
            read(transport)["sha256"]!=sha256(args.transport_decision) or
            "rgb_arm-rgb_lambert" not in measured.get("paired",{})):
        raise ValueError("The registered Stage 2 comparison and frozen Kitchen transport must match")
    frozen_transport(run,args.transport_decision)
    decision=dict(stage2=sha256(args.stage2_decision),transport=sha256(args.transport_decision),
                  scene=scene,split=sha256(run/"split.json"),stage0=spec["geometry_sha256"],historical_aov=spec["aov_sha256"])
    marker=run/"stage3-inputs.json"
    if marker.exists() and read(marker)!=decision:
        raise ValueError("Changed preregistration or decision; use an independent run")
    if not marker.exists():
        save(marker,decision)
    os.environ["EAG_PT_PATH_SEED"]="0"
    phases=lambda which:args.phase in ("all",which)
    official=[sys.executable,"_scripts/official_diffuse_reference.py","--bundle",args.bundle.resolve(),"--synthetic",
              "--dataset",legacy(scene),"--split",run/"split.json"]
    models={"b0":run/"b0/fit/iter400-plys/optimized-2d-gaussians_iter400.ply",
            "rgb_lambert":run/"rgb_lambert/fit/model.ply","rgb_arm":run/"rgb_arm/fit/model.ply",
            "aov_pbr":spec["aov"],"aov_lambert":spec["aov"]}
    if phases("fit"):
        execute(run,run/"b0/fit",["receipt.json","iter400-plys/optimized-2d-gaussians_iter400.ply"],lambda out:
                official+["--mode","fit","--eval","dev","--checkpoint",spec["stage0"],"--output",out])
        for v in ("rgb_arm","rgb_lambert"):
            execute(run,run/v/"fit",["model.ply","receipt.json"],lambda out:
                    base+["--mode","fit","--variant",v,"--checkpoint",spec["stage0"],"--output",out])
    if args.phase in ("fit","all","render64","render1024","score"):
        hashes={v:sha256(m) for v,m in models.items()}
        lock=run/"model-lock.json"
        if lock.exists() and read(lock)!=hashes:
            raise ValueError("Frozen models differ from Preregistered evaluation")
        if not lock.exists():
            save(lock,hashes)
        arm,lam=[read(run/v/"fit/receipt.json") for v in ("rgb_arm","rgb_lambert")]
        if arm["sequence"]!=lam["sequence"] or arm["source_sha256"]!=lam["source_sha256"]:
            raise ValueError("Unmatched RGB fit")
    for v in VARIANTS:
        for light in ("A","B"):
            edit=run/("aov_pbr" if v=="aov_lambert" else v)/"edited"/light
            if phases("fit"):
                execute(run,edit,["receipt.json","edited.ply"],lambda out:
                        base+["--mode","edit","--light",light,"--variant",v,"--checkpoint",models[v],"--output",out])
            for spp in (64,1024):
                if not phases(f"render{spp}"):
                    continue
                dest=run/v/f"spp{spp}"/light
                if v=="b0":
                    ids=["--frames",*read(run/"split.json")["representatives"]] if spp==1024 else []
                    execute(run,dest,["receipt.json"],lambda out:official+["--mode","render","--eval","test",
                            "--checkpoint",edit/"edited.ply","--spp",str(spp),"--output",out,*ids])
                else:
                    execute(run,dest,["receipt.json","_records.py"],lambda out:base+["--mode","render",
                            "--checkpoint",edit/"edited.ply","--variant",v,"--light",light,"--spp",str(spp),"--output",out])
    if phases("score"):
        execute(run,run/"scores",["results.json"],lambda out:[sys.executable,"-m","_scripts.score_synthetic_transfer",
                "--scene",scene,"--run",run,"--output",out])


if __name__=="__main__":
    main()
