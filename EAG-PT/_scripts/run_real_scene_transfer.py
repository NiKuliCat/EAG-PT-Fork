"""Run the locked FR and LectureRoom transfer with isolated, resumable outputs."""
import argparse
import os
from pathlib import Path
import sys

from _scripts.metal_studio_fit import read
from _scripts.kitchen_render_comparison import save, sha256
from _scripts.real_scene_transfer import dataset, SPLITS
from _scripts.run_metal_studio import execute, frozen_transport


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","run","bundle","stage2_decision"):
        p.add_argument("--"+k,required=True,type=Path)
    p.add_argument("--scene",required=True,choices=("lectureroom","classroom","conference"))
    p.add_argument("--phase",required=True,choices=("stage0","fit","render64","render1024","score","all"))
    args=p.parse_args()
    root, run, bundle = (x.resolve() for x in (args.root,args.run,args.bundle))
    if not args.stage2_decision.is_file():
        p.error("Recorded independent Stage 2 decision is required before real-scene experiments")
    decision=read(args.stage2_decision)
    candidate_lock=args.stage2_decision.parent.parent/"frozen/lock.json"
    frozen=read(candidate_lock)
    transport=args.stage2_decision.parent.parent/"transport-decision.json"
    if (decision.get("spp")!=64 or "decision" not in decision or
        sha256(candidate_lock)!=decision.get("lock_sha256") or
        decision.get("frames")!=frozen.get("test") or sha256(transport)!=frozen.get("transport_sha256") or
        "rgb_arm-rgb_lambert" not in decision.get("paired",{})):
        raise ValueError("Expected registered, camera-matched Stage 2 RGB-only decision at score64/summary.json")
    split=SPLITS/(args.scene+".json")
    config=read(split)
    data=dataset(root,args.scene)
    point_digest=sha256(data/"points3d.ply")
    if (sha256(data/"transforms.json")!=config["lights"][config["scene"]]["transforms_sha256"] or
        point_digest!=read(SPLITS/"source-audit.json")[args.scene]["points_sha256"]):
        raise ValueError("Real dataset differs from preregistration")
    run.mkdir(parents=True,exist_ok=True)
    source_transport=read(transport)
    frozen_transport(run,Path(source_transport["file"]))
    if read(run/"transport-decision.json")!=source_transport:
        raise ValueError("Real-scene native binary or selected GGX policy differs from the Stage 2 lock")
    common=dict(scene=args.scene, split=sha256(split), input_points=point_digest,
                transport_sha256=sha256(transport),selected_exact_ggx=source_transport["selected_exact_ggx"],
                real_protocol=sha256(SPLITS/"protocol.json"),
                stage2_decision=sha256(args.stage2_decision), dataset=str(data), matched_seed=0,
                evaluation="archive-linear RGB, fixed gain one; no relit GT or material GT for FR",
                B="official scene 301",C="official scene 302, published unit intensity; zero C training images")
    config_path=run/"inputs.json"
    if config_path.exists() and read(config_path)!=common:
        raise ValueError("Input or accepted decision changed; create an independent run")
    if not config_path.exists():
        save(config_path,common)
    phases=(lambda phase: args.phase in ("all",phase))
    cmd=[sys.executable,"-m","_scripts.real_scene_transfer","--root",root,"--scene",args.scene]
    official=[sys.executable,"_scripts/official_diffuse_reference.py","--bundle",bundle,"--split",split]
    s0ply="iter30000-plys/optimized-2d-gaussians.ply"
    s0=run/"stage0"/s0ply
    lecture=args.scene=="lectureroom"
    if phases("stage0"):
        def launch(out):
            return [sys.executable,"0-radiant-scene-reconstruction.py","--NVS_DATASET_PATH",data,
                    "--NVS_CAMERA_SPLIT",split,"--NVS_EVAL_SPLIT","dev","--DATASET_IS_SYNTHETIC","false",
                    "--ITERATION",30000,"--LOSS_NORMAL_SUPERVISION",.5,"--LOSS_NORMAL_CONSISTENCY",.05,
                    "--OUTPUT_FOLDER_SUFFIX",os.path.relpath(out,Path("_output").resolve())]
        execute(run,run/"stage0",[s0ply,"main-duration.py"],launch)
    b0path=run/"b0-fit"/"iter400-plys/optimized-2d-gaussians_iter400.ply"
    bcal=run/"B-calibration"/"receipt.json"
    if phases("fit"):
        if lecture:
            execute(run,run/"B-calibration",["receipt.json"],lambda o:
                    cmd+["--mode","calibrate","--checkpoint",s0,"--output",o])
        execute(run,run/"b0-fit",["receipt.json",str(b0path.relative_to(run/"b0-fit"))],lambda o:
                official+["--mode","fit","--dataset",data,"--checkpoint",s0,"--eval","dev","--output",o])
    variants=["rgb_lambert","rgb_arm"]
    conditions=["A","AB"] if lecture else ["A"]
    for condition in conditions:
        options=["--dual","--calibration",bcal] if condition=="AB" else []
        if phases("fit"):
            for variant in variants:
                execute(run,run/condition/variant/"fit",["model.ply","receipt.json"],lambda o:
                        cmd+["--mode","fit","--checkpoint",s0,"--variant",variant,"--output",o,*options])
        if args.phase in ("render64","render1024","score","all"):
            hashes={v:sha256(run/condition/v/"fit/model.ply") for v in variants}
            hashes["b0"]=sha256(b0path)
            lock=dict(inputs=sha256(config_path), models=hashes, condition=condition,
                      transport_sha256=sha256(run/"transport-decision.json"),
                      B_calibration=sha256(bcal) if condition=="AB" else None)
            where=run/condition/"model-lock.json"
            if where.exists() and lock!=read(where):
                raise ValueError("Locked transfer model changed")
            if not where.exists():
                save(where,lock)
        cases=(["b0"] if condition=="A" else [])+variants
        for spp in (64,1024):
            if not phases(f"render{spp}"):
                continue
            for variant in cases:
                path=b0path if variant=="b0" else run/condition/variant/"fit/model.ply"
                for light in ("ABC" if lecture else "A"):
                    prefix=run/condition/variant
                    target=prefix/f"spp{spp}"/light
                    render=cmd+["--mode","render","--checkpoint",path,"--variant",variant,"--light",light,"--spp",spp,*options]
                    if variant=="b0":
                        edit=prefix/"edited"/light
                        execute(run,edit,["edited.ply","receipt.json"],lambda o:render+["--output",o])
                        ids=["--frames",*config["representatives"]] if spp==1024 else []
                        execute(run,target,["receipt.json"],lambda o:official+[
                            "--mode","render","--dataset",dataset(root,args.scene,light),
                            "--eval","test","--checkpoint",edit/"edited.ply","--spp",spp,"--output",o,*ids])
                    else:
                        execute(run,target,["receipt.json","_records.py"],lambda o:render+["--output",o])
        if phases("score"):
            execute(run,run/condition/"scores",["results.json"],lambda o:
                [sys.executable,"-m","_scripts.score_real_scene_transfer","--root",root,"--scene",args.scene,
                 "--run",run,"--output",o,"--condition",condition])


if __name__=="__main__":
    main()
