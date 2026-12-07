"""Audit the published 101 fits and their paired Modern Kitchen 202/303 repeats."""
import argparse
from functools import lru_cache
import math
from pathlib import Path
import subprocess

from _scripts.kitchen_render_comparison import save, sha256
from _scripts.metal_studio_fit import verify_frozen
from _scripts.modern_kitchen_fit import check_frozen_panels, check_lighting_pair, read, schedule
from _scripts.modern_kitchen_stage0 import verify_full, verify_stage


REFERENCE_COMMIT = "2221826261cdf84d6a31d4ce7508cd5e986ec317"
FIT_SOURCES = [
    "_scripts/modern_kitchen_fit.py", "_scripts/metal_studio_rgbfit.py",
    "_scripts/metal_studio_fit.py", "_scripts/kitchen_render_comparison.py",
    "_docs/metal-studio-protocol.json", "libraries",
]
RUN_FIELDS = ("supervision", "lighting", "frozen_phase2", "device")


@lru_cache(None)
def check_fit_code(commit):
    subprocess.run(["git", "diff", "--quiet", REFERENCE_COMMIT, commit, "--", *FIT_SOURCES],
                   check=True, cwd=Path(__file__).resolve().parents[1])


def require_values(record, expected, path):
    for key, value in expected.items():
        if record.get(key) != value:
            raise ValueError(f"{path}: unexpected {key}")


def check_steps(steps, expected, variant, recorded_seconds):
    if len(steps) != len(expected) or len(steps) != 800:
        raise ValueError("Expected 800 material-fit steps")
    for i, (row, camera) in enumerate(zip(steps, expected), 1):
        if row["step"] != i or row["camera"] != camera:
            raise ValueError(f"Unexpected step or camera/light identity at {i}")
        size = 2 if variant == "rgb_arm" and i <= 400 else 1
        gradients = row["grad_l2"]
        if len(gradients) != size or not all(math.isfinite(x) and x >= 0 for x in gradients):
            raise ValueError(f"Invalid gradients at step {i}")
        if not all(math.isfinite(row[k]) and row[k] >= 0 for k in ("pq", "linear", "seconds")):
            raise ValueError(f"Invalid errors or timing at step {i}")
    elapsed = sum(step["seconds"] for step in steps)
    if elapsed <= 0 or not math.isclose(elapsed, recorded_seconds, rel_tol=1e-9):
        raise ValueError("Fit timing does not match the step log")


def audit_arm(folder, source, names, seed, lights, variant, common, reference):
    expected = [list(pair) for pair in schedule(names, seed, lights, 400)]
    fit = read(folder / "receipt.json")
    require_values(fit, {**common, **reference, "seed": seed, "variant": variant,
                   "training_lights": list(lights), "sequence": expected,
                   "phase_light_counts": {"A": 400} if lights == "A" else {"A": 200, "B": 200}}, folder)
    check_fit_code(fit["code_commit"])
    check_steps(read(folder / "steps.json"), expected, variant, fit["seconds_training"])
    phase, final = folder / "phase1.ply", folder / "model.ply"
    require_values(fit, {"phase1_sha256": sha256(phase), "output_sha256": sha256(final)}, folder)
    albedo = {"albedos_0", "albedos_1", "albedos_2"}
    pbr = variant == "rgb_arm"
    verify_frozen(source, phase, albedo | {"roughnesses"} if pbr else albedo)
    frozen = verify_frozen(phase, final, {"metallics"} if pbr else albedo)
    require_values(fit, {"frozen_phase2": frozen}, folder)
    retained = common["fit_point_count"]
    for ply in (phase, final):
        check_frozen_panels(source, ply, retained)
    freeze = read(folder / "panel-freeze.json")
    require_values(freeze, {"retained_count": retained, "output_sha256": fit["output_sha256"],
                            "frozen_panel_count": common["gaussians"] - retained,
                            "all_panel_properties_bitwise": True}, folder)
    wall = freeze["material_fit_wall_s"]
    if not math.isfinite(wall) or wall < fit["seconds_training"] or fit["peak_torch_allocated_bytes"] <= 0:
        raise ValueError(f"Invalid wall time or memory in {folder}")
    return {
        "code_commit": fit["code_commit"], "phase1_sha256": fit["phase1_sha256"],
        "output_sha256": fit["output_sha256"], "fit_receipt_sha256": sha256(folder / "receipt.json"),
        "step_log_sha256": sha256(folder / "steps.json"), "freeze_receipt_sha256": sha256(folder / "panel-freeze.json"),
        "steps": len(expected), "phase_light_counts": fit["phase_light_counts"],
        "material_parameters": retained * (5 if pbr else 3),
        "fit_wall_seconds": wall, "seconds_training": fit["seconds_training"],
        "peak_torch_allocated_bytes": fit["peak_torch_allocated_bytes"],
    }


def audit(dataset, source_run, repeats):
    verify_full(dataset)
    verify_stage(dataset, source_run / "stage0", 30000)
    names = read(dataset / "splits.json")["train"]
    lamps = source_run / "lights"
    lamp = read(lamps / "receipt.json")
    geo = read(source_run / "stage0" / "receipt.json")
    gate = read(source_run / "gate" / "receipt.json")
    require_values(lamp, {"source_sha256": geo["geometry_sha256"]}, lamps)
    models = {light: sha256(lamps / (light + ".ply")) for light in ("A", "B")}
    require_values(lamp, {"models": models}, lamps)
    require_values(gate, {"passed": True, "models": models}, source_run / "gate")
    check_lighting_pair(lamps / "A.ply", lamps / "B.ply", lamp["retained_count"])
    common = dict(scene="modern-kitchen", source_sha256=models["A"], canonical_source_sha256=models["A"],
                  light_B_sha256=models["B"], panel_receipt_sha256=sha256(lamps / "receipt.json"),
                  split_sha256=sha256(dataset / "splits.json"),
                  transforms_sha256=sha256(dataset / "loaders/A_train/transforms.json"),
                  spp=16, steps_per_phase=400, lr=.01, fixed_proposal=True, native_singlebounce_seed=0,
                  fit_point_count=lamp["retained_count"], gaussians=lamp["total_count"])
    arms = {}
    for lights in ("A", "AB"):
        for variant in ("rgb_lambert", "rgb_arm"):
            relative = Path("arms") / lights / variant
            baseline = read(source_run / relative / "receipt.json")
            require_values(baseline, {"code_commit": REFERENCE_COMMIT}, source_run / relative)
            reference = {k: baseline[k] for k in RUN_FIELDS}
            for seed in (101, 202, 303):
                run = source_run if seed == 101 else repeats / f"seed{seed}"
                key = f"{seed}/{lights}/{variant}"
                arms[key] = audit_arm(run / relative, lamps / "A.ply", names, seed, lights,
                                      variant, common, reference)
    return dict(reference_commit=REFERENCE_COMMIT, common_configuration=common,
                train_camera_count=len(names), seeds=[101, 202, 303], arms=arms,
                stage0_geometry_sha256=geo["geometry_sha256"], stage0_commit=geo["code_commit"],
                gate_sha256=sha256(source_run / "gate" / "receipt.json"),
                inputs_manifest_sha256=sha256(dataset / "ab-inputs.json"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("dataset", "source-run", "repeats", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.dataset, args.source_run, args.repeats)
    if args.output.exists():
        if read(args.output) != result:
            raise ValueError(f"Existing audit conflicts with checked fits: {args.output}")
    else:
        save(args.output, result)
    print(f"Verified {len(result['arms'])} material fits; {args.output}", flush=True)


if __name__ == "__main__":
    main()
