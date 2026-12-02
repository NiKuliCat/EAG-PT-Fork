"""Verify locked models and summarize fresh GT, timings and the largest PSNR gaps."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from libraries.bake_teachers import digest
from libraries.utilities import UTILITIES_IO
from _scripts.roadmap_bake import array
from _scripts.run_baking_quality import read, freeze
from _scripts.score_window_edit import srgb


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--v3",action="store_true",help="Use third-round model and reference receipts")
    args = p.parse_args()
    rng = np.random.default_rng(20261203)
    summary = {}
    for scene in ("kitchen","metal-studio"):
        run = args.run/scene
        lock = read(run/"candidate-lock.json")
        records = {}
        arms = list(lock["exports"]) if args.v3 else ["baseline","candidate"]
        paired_teacher = None
        for arm in arms:
            out = run/("fresh-"+arm)
            receipt,score = read(out/"receipt.json"),read(out/"evaluation.json")
            model = lock["exports"][arm]["sha256"] if args.v3 else lock["models"][arm]
            if (receipt["model" if args.v3 else "model_sha256"]!=model or
                    receipt["lock" if args.v3 else "candidate_lock"]!=digest(run/"candidate-lock.json")):
                raise ValueError("Model lock mismatch")
            if receipt["gt" if args.v3 else "gt_index"]!=digest(run/"reference/gt-index.json") or receipt["teachers"]!=digest(run/"fresh64/teachers.json"):
                raise ValueError("Unpaired references")
            samples = score["raw_end_to_end_ms"]
            if len(samples)!=500 or score["end_to_end"]["p95_ms"]!=float(np.percentile(samples,95)):
                raise ValueError("Cannot reproduce p95")
            gaps = {name:v["baked_to_gt"]["srgb_psnr"]-v["teacher_to_gt"]["srgb_psnr"] for name,v in score["views"].items()}
            delta = float(np.mean(list(gaps.values())))
            if len(gaps)!=50 or abs(delta-score["psnr_difference_db"])>1e-9:
                raise ValueError("Cannot reproduce mean paired PSNR")
            teacher = {name:v["teacher_to_gt"] for name,v in score["views"].items()}
            if paired_teacher is not None and teacher!=paired_teacher:
                raise ValueError("Teacher scores differ between paired arms")
            paired_teacher = teacher
            records[arm] = dict(model_sha256=model,metrics=score["means"],delta_db=delta,
                psnr_pass=delta>=-1,timing_pass=score["end_to_end"]["p95_ms"]<=33.3,kernel=score["kernel"],
                end_to_end=score["end_to_end"],worst=sorted(gaps,key=gaps.get)[:2],evaluation=digest(out/"evaluation.json"),
                commit=receipt["commit"],peak_process_mib=read(out.resolve().parent/"exit.json")["peak_process_gpu_memory_mib_sampled"])
            if args.v3:
                values = np.array(list(gaps.values()))
                boot = rng.choice(values,size=(5000,len(values)),replace=True).mean(1)
                records[arm].update(paired_ci95=np.percentile(boot,[2.5,97.5]).tolist(),
                                    views_at_quality_threshold=int((values>=-1).sum()))
        pick = lock["selected"]
        teachers = {c["name"]:c["file"] for c in read(run/"fresh64/teachers.json")["cameras"]}
        labels = ["v1 bake", "candidate"]
        if args.v3:
            labels = ["v2 LR .001", "scaled HDR step"] if scene=="kitchen" else ["v1 fixed RGB"]
        canvas = Image.new("RGB",(540*(2+len(arms)),384*2))
        draw = ImageDraw.Draw(canvas)
        for i,name in enumerate(records[pick]["worst"]):
            images = [run/"reference/Image"/(name+".exr"), run/"fresh64"/teachers[name],
                      *[run/("fresh-"+arm)/"predictions"/(name+".exr") for arm in arms]]
            for j,(path,label) in enumerate(zip(images,["Cycles GT","64 SPP teacher",*labels],strict=True)):
                frame = srgb(array(UTILITIES_IO.ReadExrImage(path)))
                canvas.paste(Image.fromarray(np.uint8(np.rint(255*frame))),(540*j,384*i+24))
                draw.text((540*j+4,384*i+4),f"{scene} {name}  {label}",fill="white")
        canvas.save(run/"fresh-review.png")
        if args.v3:
            canvas.save(run/"fresh-review.webp",quality=89,method=6)
        summary[scene] = dict(selected=pick,passed=records[pick]["psnr_pass"] and records[pick]["timing_pass"],
            arms=records,figure=digest(run/"fresh-review.png"),lock=digest(run/"candidate-lock.json"))
    freeze(args.run/"completed.json",summary)


if __name__=="__main__":
    main()
