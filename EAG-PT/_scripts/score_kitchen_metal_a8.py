"""Apply the locked, whole-frame Kitchen A8 gate to the reloaded 400-step Metallic result."""
import argparse
import json
from pathlib import Path

import numpy as np

from _scripts.diagnose_kitchen_relighting import Inputs, RGB, manifest
from _scripts.kitchen_metal_fit import PROTOCOL
from _scripts.kitchen_render_comparison import save, sha256
from _scripts.score_window_edit import matched_cameras, perceptual_scores, psnr, render_directory, srgb


def scores(inputs, folder, stem, spp, target):
    result = {}
    reference = srgb(target)
    full = np.ones(target.shape[:2], dtype=bool)
    for mode, tag in (("noisy", "noisy*"), ("denoised", "duration*_denoised*")):
        matches = list(folder.glob(f"{stem}_spp{spp}_radiance_{tag}.exr"))
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one {mode} image for {stem} in {folder}")
        pred = inputs.exr(matches[0], RGB)
        result[f"{mode}_linear_mae"] = float(np.abs(pred-target).mean(dtype=np.float64))
        result[f"{mode}_psnr"] = psnr((srgb(pred)-reference)**2, full)
        if mode == "denoised":
            result.update({"denoised_" + k: v for k, v in perceptual_scores(pred, target).items()})
    return result


def means(rows, label):
    keys = next(iter(rows.values()))[label]
    return {key: float(np.mean([row[label][key] for row in rows.values()])) for key in keys}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--train-output", type=Path, required=True)
    p.add_argument("--candidate-s0", type=Path, required=True, help="2-pathtracing-spp64 directory")
    p.add_argument("--candidate-s100", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    protocol = json.loads(PROTOCOL.read_text())
    spec = protocol["a8"]
    material = json.loads((args.train_output / "summary.json").read_text())
    ply = args.train_output / "metallic.ply"
    if material["steps"] != 400 or material["protocol_sha256"] != sha256(PROTOCOL) or material["output_sha256"] != sha256(ply):
        raise ValueError("Adoption requires the verified 400-step checkpoint")
    inputs = Inputs()
    source, original, relit = [manifest(inputs, p) for p in (args.dataset, Path(spec["reference"]) / "original",
                                                             Path(spec["reference"]) / "relit")]
    ids = protocol["heldout"]["subset"]
    views = matched_cameras(source, original, relit, ",".join(map(str, ids)))
    all_rows, summary = {}, {}
    for scenario, folder in ((0, args.candidate_s0), (100, args.candidate_s100)):
        candidate_run_log = Path("logs") / (folder.parent.name + ".log")
        metadata = {}
        for line in inputs.track(candidate_run_log).read_text().splitlines():
            if "=" in line:
                key, value = line.split("=", 1)
                metadata.setdefault(key, value)
        fixed = {"scenario": str(scenario), "spp": str(spec["spp"]), "bounce_limit": str(spec["bounces"]),
                 "use_russian_roulette": "false", "kitchen_window_clip": "false",
                 "exclude_shadow_source": "true", "exclude_shadow_target": "true"}
        if any(metadata.get(k) != v for k,v in fixed.items()) or float(metadata["shadow_tmin"]) != spec["shadow_tmin"]:
            raise ValueError(f"A8 scenario {scenario} log does not match the locked render settings")
        if [float(x) for x in metadata["kitchen_lightball_center"].split(",")] != spec["sphere_center"]:
            raise ValueError("Unexpected sphere location in the candidate renderer")
        if sha256(Path(metadata["ply_path"])) != material["output_sha256"]:
            raise ValueError(f"A8 scenario {scenario} did not render the verified Metallic PLY")
        gt_root = Path(spec["reference"]) / ("original" if scenario == 0 else "relit")
        baseline = [Path(v) for v in spec[f"stage1_s{scenario}"]]
        rows = {}
        for idx, (name, old_name, new_name) in views.items():
            stem = new_name if scenario else old_name
            target = inputs.exr(gt_root / "Image" / (stem + ".exr"), RGB)
            first = render_directory(baseline, name, spec["spp"])
            rows[idx] = {"camera": name, "registered_gt": stem,
                         "stage1": scores(inputs, first, name, spec["spp"], target),
                         "fitted": scores(inputs, folder, name, spec["spp"], target)}
        all_rows[str(scenario)] = rows
        previous, current = means(rows, "stage1"), means(rows, "fitted")
        delta = current["denoised_psnr"] - previous["denoised_psnr"]
        summary[str(scenario)] = {"stage1": previous, "fitted": current, "denoised_psnr_delta_db": delta,
                                  "passed": delta >= -protocol["adoption"]["maximum_mean_denoised_psnr_drop_db_per_scene"]}
    save(args.output, {
        "protocol_sha256": sha256(PROTOCOL), "stage1_sha256": material["source_sha256"],
        "checkpoint_sha256": material["output_sha256"], "candidate_output": str(args.train_output),
        "scenes": summary, "per_view": all_rows, "material_gate": material["material_adoption_gate"],
        "adopt": material["material_adoption_gate"]["passed"] and all(s["passed"] for s in summary.values()),
        "inputs_sha256": inputs.hashes,
    })


if __name__ == "__main__":
    main()
