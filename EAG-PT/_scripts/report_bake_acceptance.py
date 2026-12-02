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
    args = p.parse_args()
    summary = {}
    for scene in ("kitchen","metal-studio"):
        run = args.run/scene
        lock = read(run/"candidate-lock.json")
        records = {}
        for arm in ("baseline","candidate"):
            out = run/("fresh-"+arm)
            receipt,score = read(out/"receipt.json"),read(out/"evaluation.json")
            if receipt["model_sha256"]!=lock["models"][arm] or receipt["candidate_lock"]!=digest(run/"candidate-lock.json"):
                raise ValueError("Model lock mismatch")
            if receipt["gt_index"]!=digest(run/"reference/gt-index.json") or receipt["teachers"]!=digest(run/"fresh64/teachers.json"):
                raise ValueError("Unpaired references")
            samples = score["raw_end_to_end_ms"]
            if len(samples)!=500 or score["end_to_end"]["p95_ms"]!=float(np.percentile(samples,95)):
                raise ValueError("Cannot reproduce p95")
            gaps = {name:v["baked_to_gt"]["srgb_psnr"]-v["teacher_to_gt"]["srgb_psnr"] for name,v in score["views"].items()}
            delta = float(np.mean(list(gaps.values())))
            if len(gaps)!=50 or abs(delta-score["psnr_difference_db"])>1e-9:
                raise ValueError("Cannot reproduce mean paired PSNR")
            records[arm] = dict(model_sha256=lock["models"][arm],metrics=score["means"],delta_db=delta,
                psnr_pass=delta>=-1,timing_pass=score["end_to_end"]["p95_ms"]<=33.3,kernel=score["kernel"],
                end_to_end=score["end_to_end"],worst=sorted(gaps,key=gaps.get)[:2],evaluation=digest(out/"evaluation.json"),
                commit=receipt["commit"],peak_process_mib=read(out.resolve().parent/"exit.json")["peak_process_gpu_memory_mib_sampled"])
        pick = lock["selected"]
        teachers = {c["name"]:c["file"] for c in read(run/"fresh64/teachers.json")["cameras"]}
        canvas = Image.new("RGB",(540*4,384*2))
        draw = ImageDraw.Draw(canvas)
        for i,name in enumerate(records[pick]["worst"]):
            images = [run/"reference/Image"/(name+".exr"), run/"fresh64"/teachers[name],
                      run/"fresh-baseline/predictions"/(name+".exr"),run/"fresh-candidate/predictions"/(name+".exr")]
            for j,(path,label) in enumerate(zip(images,("Cycles GT","64 SPP teacher","v1 bake","candidate"))):
                frame = srgb(array(UTILITIES_IO.ReadExrImage(path)))
                canvas.paste(Image.fromarray(np.uint8(np.rint(255*frame))),(540*j,384*i+24))
                draw.text((540*j+4,384*i+4),f"{scene} {name}  {label}",fill="white")
        canvas.save(run/"fresh-review.png")
        summary[scene] = dict(selected=pick,passed=records[pick]["psnr_pass"] and records[pick]["timing_pass"],
            arms=records,figure=digest(run/"fresh-review.png"),lock=digest(run/"candidate-lock.json"))
    freeze(args.run/"completed.json",summary)


if __name__=="__main__":
    main()
