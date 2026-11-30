"""Run one fixed-light bake after the cross-scene decision, preserving every attempt."""

import argparse
import json
import os
from pathlib import Path
import sys

from _scripts.kitchen_render_comparison import save, sha256
from _scripts.run_metal_studio import execute, frozen_transport


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("dataset", "ground-truth", "manifest", "edited", "transport", "cross-scene", "run"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--scenario", required=True, type=int)
    args = p.parse_args()
    run = args.run.resolve()
    run.mkdir(parents=True, exist_ok=True)
    protocol = Path(__file__).resolve().parents[1]/"_docs/roadmap-baking-protocol.json"
    decision = json.loads(args.cross_scene.read_text())
    if set(decision["five_scene_results"]) != {"kitchen","livingroom","classroom","conference","lectureroom"}:
        raise ValueError("Expected the locked five-scene result index")
    identity = {"protocol":sha256(protocol),"edited_model":sha256(args.edited),"split":sha256(args.manifest),
                "geometry_cameras":sha256(args.dataset/"transforms.json"),
                "edited_gt_cameras":sha256(args.ground_truth/"transforms.json"),
                "cross_scene":sha256(args.cross_scene),"dataset":str(args.dataset.resolve()),
                "gt":str(args.ground_truth.resolve()),"scenario":args.scenario,"run":str(run)}
    if (run/"inputs.json").exists() and json.loads((run/"inputs.json").read_text()) != identity:
        raise ValueError("Registered input changed. Use a new output directory.")
    save(run/"inputs.json",identity)
    frozen_transport(run,args.transport)
    os.environ["EAG_PT_PATH_SEED"] = "0"
    base = [sys.executable,"-m","_scripts.roadmap_bake"]
    flags = ["--dataset",args.dataset,"--manifest",args.manifest,"--edited",args.edited,"--scenario",args.scenario]

    def teacher(label, subset, spp):
        execute(run,run/label,["receipt.json","teachers.json"],lambda out:
                base+["teacher",*flags,"--subset",subset,"--spp",spp,"--out",out])

    def fit(label, images, subset):
        execute(run,run/label,["receipt.json","bake.json","baked.ply"],lambda out:
                base+["fit",*flags,"--subset",subset,"--teachers",run/images,"--out",out])

    def score(label, images, subset):
        execute(run,run/label,["receipt.json","evaluation.json"],lambda out:
                base+["measure",*flags,"--subset",subset,"--teachers",run/images,"--baked",run/"fit/baked.ply",
                      "--ground-truth",args.ground_truth,"--out",out])

    teacher("pilot64","smoke",64)
    fit("shuffled-pilot","pilot64","smoke")
    pilot = json.loads((run/"pilot64/receipt.json").read_text())
    train_count = len(json.loads(args.manifest.read_text())["splits"]["train"])
    save(run/"teacher-budget.json",{"spp":64,"train_cameras":train_count,"pilot_total_seconds":pilot["seconds"],
         "estimated_train_seconds_including_per_job_overhead":pilot["seconds"]*train_count/len(pilot["frames"]),
         "representative_spp":1024})
    teacher("train64","train",64)
    fit("fit","train64","train")
    teacher("test64","test",64)
    teacher("representatives1024","representatives",1024)
    score("score64","test64","test")
    score("score1024","representatives1024","representatives")
    bake = json.loads((run/"fit/bake.json").read_text())
    scores = {s:json.loads((run/f"score{s}/evaluation.json").read_text()) for s in (64,1024)}
    save(run/"result.json",{"inputs":identity,"transport":json.loads((run/"transport-decision.json").read_text()),
         "selected_spp":64,"training_steps":bake["steps"],"training_seconds":bake["seconds"],
         "baked_sha256":bake["baked_sha256"],"size_bytes":bake["bytes"],"frozen_fields":bake["frozen_fields"],
         "scores":{s:{k:v for k,v in row.items() if k not in ("raw_kernel_ms","raw_end_to_end_ms","views")}
                   for s,row in scores.items()},"timing_passed":scores[64]["p95_passed"],
         "quality_passed":scores[64]["quality_passed"]})


if __name__ == "__main__":
    main()
