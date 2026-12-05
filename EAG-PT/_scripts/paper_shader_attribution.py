"""Switch only the BRDF on the frozen RGB PBR model on every registered relit test camera."""
import argparse
import fcntl
from pathlib import Path
import subprocess
import sys

import numpy as np

from _scripts.diagnose_kitchen_relighting import Inputs, RGB
from _scripts.kitchen_render_comparison import save, sha256
from _scripts.metal_studio_score import rendered
from _scripts.run_baking_quality import freeze, read
from _scripts.run_metal_studio import execute, frozen_transport
from _scripts.score_paper_cost import means, pooled, regions, target
from _scripts.score_real_scene_transfer import assess


SCENES = ("kitchen", "livingroom", "lectureroom")
FIELDS = ("linear_mae", "psnr", "lpips", "hdr_flip")
ARM = "rgb_arm_as_lambert"


def paired(rows, names):
    indices = np.random.default_rng(1205).integers(len(names), size=(5000, len(names)))
    result = {}
    for key in FIELDS:
        values = np.array([rows["rgb_arm"][n][key] - rows[ARM][n][key] for n in names])
        result[key] = dict(delta=float(values.mean()), ci95=np.percentile(values[indices].mean(1), [2.5,97.5]).tolist(),
                           pbr_lower=int((values < 0).sum()))
    for key in rows["rgb_arm"][names[0]]["regions"]:
        weights = np.array([rows["rgb_arm"][n]["regions"][key]["pixels"] for n in names])
        diff = np.array([rows["rgb_arm"][n]["regions"][key]["error_sum"]-rows[ARM][n]["regions"][key]["error_sum"]
                         for n in names])
        den = weights[indices].sum(1)
        valid = den > 0
        result[key] = dict(pixels=int(weights.sum()), views=int((weights>0).sum()),
                           delta=float(diff.sum()/weights.sum()),
                           ci95=np.percentile(diff[indices].sum(1)[valid]/den[valid], [2.5,97.5]).tolist())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("baseline", "run"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--spot64", action="store_true", help="Repeat the shading contrast at the published image-quality budget")
    args = parser.parse_args()
    old, run = args.baseline.resolve(), args.run.resolve()
    full = run/"confirmation/report"
    out = run/("shader-only-64" if args.spot64 else "shader-only")
    if old.is_relative_to(run) or run.is_relative_to(old):
        raise ValueError("Require distinct experiment roots")
    primary = read(full/"completed.json")
    scores = read(full/"per-view.json")
    spp = 64 if args.spot64 else 16
    selection = {}
    if args.spot64:
        hist = read(run/"report/existing-per-view.json")
        regional = read(run/"report/kitchen-regions.json")["64/rgb_arm/B/denoised"]
        crops = read(run/"metal-review/crops.json")["cameras"]
        for scene in SCENES:
            scans = read(run/scene/"rgb_arm/timing.json")["names"]
            names = list(dict.fromkeys([*scans,*(crops if scene=="kitchen" else [])]))
            selection[scene] = names
            data = hist[scene]["views"][f"64/rgb_arm/{hist[scene]['light']}/denoised"]
            scores[scene]["rgb_arm"] = {n:dict(**data[n], regions={k:regional[n][k] for k in ("metal","metal_highlight")}
                                                if scene=="kitchen" else {}) for n in names}
    out.mkdir(exist_ok=True)
    with (out/"runner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        frozen_transport(out, old/"kitchen-hdr/freeze.json")
        protocol = dict(control=ARM, candidate="rgb_arm", spp=spp, scenes=list(SCENES),
                        cameras="all 50, 50 and 13 historical relit cameras", change="same edited PLY, toggle native Lambert shading",
                        confirmation=sha256(full/"completed.json"), per_view=sha256(full/"per-view.json"))
        if args.spot64:
            protocol.update(cameras=selection, history=sha256(run/"report/existing-per-view.json"),
                            regions=sha256(run/"report/kitchen-regions.json"),crops=sha256(run/"metal-review/crops.json"))
        freeze(out/"protocol.json", protocol)
        for scene in SCENES:
            if subprocess.check_output(["nvidia-smi","--query-compute-apps=pid","--format=csv,noheader"],text=True).strip():
                raise RuntimeError("GPU busy")
            execute(out, out/scene/ARM, ["timing.json"], lambda path: [sys.executable, "-u", "-m", "_scripts.paper_render_cost",
                    "--scene", scene, "--arm", ARM, "--baseline", old, "--output", path,
                    *(["--shader64-views",*selection[scene]] if args.spot64 else [])])
        result = {}
        audit = {}
        for scene in SCENES:
            base = old/("benchmark-"+scene)
            split = None if scene=="lectureroom" else read(base/"split.json")
            folder = out/scene/ARM
            rec = read(folder/"timing.json")
            ref = read(run/scene/"rgb_arm/timing.json")
            names = rec["names"]
            reference = scores[scene]["rgb_arm"]
            if (any(rec[k]!=ref[k] for k in ("model","split","native","registered","device"))
                    or set(names)!=set(reference) or len(set(names))!=len(names)
                    or [(row["name"],row["spp"]) for row in rec["rows"]]!=[(n,spp) for n in names]):
                raise ValueError(f"Failed to pair frozen model and cameras for {scene}")
            inputs = Inputs()
            control = {}
            for name in names:
                gt, masks = target(name, scene, old, split, inputs)
                im = inputs.exr(rendered(folder, name, spp, "denoised"), RGB)
                local = regions(im, gt, masks)
                if any(v["pixels"]!=reference[name]["regions"][k]["pixels"] for k,v in local.items()):
                    raise ValueError("Mask mismatch")
                control[name] = dict(**assess(im,gt,True), regions=local)
            rows = {"rgb_arm":reference, ARM:control}
            stats = {arm:dict(**means(data,FIELDS),regions=pooled({n:d["regions"] for n,d in data.items()}))
                     for arm,data in rows.items()}
            if not args.spot64 and any(abs(stats["rgb_arm"][k]-primary["summary"][scene]["all"]["rgb_arm"][k])>1e-8 for k in FIELDS):
                raise ValueError("Changed reference means")
            result[scene] = dict(count=len(names), model=rec["model"], native=rec["native"], receipt=sha256(folder/"timing.json"),
                                 means=stats, paired=paired(rows,names))
            audit[scene] = dict(control=control, inputs=inputs.hashes)
        save(out/"per-view.json", audit)
        save(out/"completed.json", dict(scenes=result, protocol=sha256(out/"protocol.json"),
                                        rows=sha256(out/"per-view.json"),commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()))


if __name__=="__main__":
    main()
