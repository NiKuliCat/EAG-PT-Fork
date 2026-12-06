"""Reconstruct the shared EAG geometry exclusively from released A training observations."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import time

from _scripts.kitchen_render_comparison import save, sha256


# Original A/B delivery. The four transforms, splits, panels and the payload manifest
# are tar metadata entries and are not listed among the 405 hashed EXR/PLY payloads.
A_TRAIN = "loaders/A_train"
TRAIN_POSES_SHA = "7b5a35f4e54d919aeb3372dd338a729fd5a5a2e89a94760c8493e73683c2735c"
DEV_POSES_SHA = "51d41006192953129fb8a6abd3d2f0fd3cc3c35827ad2902816786f6976349ca"
METADATA = {
    "ab-inputs.json":"f7152635e38123ed0cc17bc6c42966bab247e508ec247b5c32453c4b68c9ea58",
    "splits.json":"ca46f5e6b1bdb2bc0944348b37c8558a815c6f43abe5cafd589bcf91b317aa1a",
    "panels.json":"f4e6d61caab425311df6b437ed2bc70fbda2d5d4cb96b2c341f8ac43dc058c63",
    A_TRAIN+"/transforms.json":TRAIN_POSES_SHA, "loaders/B_train/transforms.json":TRAIN_POSES_SHA,
    "loaders/A_dev/transforms.json":DEV_POSES_SHA, "loaders/B_dev/transforms.json":DEV_POSES_SHA,
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def checked(root, rel, expected):
    actual = sha256(root/rel)
    if actual != expected:
        raise ValueError("Digest mismatch in " + rel)
    return actual


def geometry_inputs(root):
    meta = {p:checked(root,p,METADATA[p]) for p in ("ab-inputs.json","splits.json",A_TRAIN+"/transforms.json")}
    source = read(root/"ab-inputs.json")
    splits = read(root/"splits.json")
    names = splits["train"]
    data = root/"loaders/A_train"
    if (source["splits"] != splits or len(names)!=32 or len(set(names))!=32 or
            [f["file_name"] for f in read(data/"transforms.json")["frames"]] != names):
        raise ValueError("Stage 0 requires all 32 A training poses")
    fields = ("Image","Normal","Depth","Emit")
    payloads = [f"{A_TRAIN}/{field}/{name}.exr" for name in names for field in fields]
    payloads.append(A_TRAIN+"/points3d.ply")
    # The legacy camera loader reads optional alpha if supplied. This protocol uses depth-valid alpha.
    if any((data/"Alpha-exr"/(n+".exr")).exists() for n in names):
        raise ValueError("Unregistered alpha images present in the A training partition")
    files = {p:checked(root,p,source["files"][p]) for p in payloads}
    return dict(schema=1, views=names, files=files, metadata=meta)


def verify_full(root):
    for p,digest in METADATA.items():
        checked(root,p,digest)
    payloads = read(root/"ab-inputs.json")["files"]
    for p,digest in payloads.items():
        checked(root,p,digest)
    print(f"Verified all {len(payloads)} registered A/B payloads and {len(METADATA)} metadata files.",flush=True)


def verify_stage(root, output, iterations):
    rec = read(output/"receipt.json")
    ledger = output/"geometry-inputs.json"
    if (sha256(ledger)!=rec["geometry_inputs_sha256"] or read(ledger)!=geometry_inputs(root)
            or rec["iterations"]!=iterations or rec["seed"]!="official setup_torch_and_random"):
        raise ValueError(f"Existing {iterations}-iteration geometry does not match this A training partition")
    ledger_data = read(ledger)
    if (rec["views"] != ledger_data["views"] or rec["matched_train_count"]!=32 or
            rec["input_points_sha256"] != ledger_data["files"][A_TRAIN+"/points3d.ply"] or
            rec["pose_sha256"] != ledger_data["metadata"][A_TRAIN+"/transforms.json"]):
        raise ValueError("Geometry receipt disagrees with the A training input ledger")
    checked(output,f"iter{iterations}-plys/optimized-2d-gaussians.ply",rec["geometry_sha256"])
    checked(output,"training-trace.json",rec["trace_sha256"])
    print(f"Verified {iterations} iterations, geometry {rec['geometry_sha256']}, inputs {rec['geometry_inputs_sha256']}",flush=True)


def train(root, output, iterations):
    from libraries.classes import EAGNvsDataset
    from libraries.configs import TracerConfig
    from libraries.utilities import setup_torch_and_random
    import torch

    ledger = geometry_inputs(root)
    names = ledger["views"]
    output.mkdir(parents=True, exist_ok=False)
    ledger_path = output/"geometry-inputs.json"
    save(ledger_path, ledger)
    data = root/A_TRAIN
    manifest = data/"transforms.json"
    setup_torch_and_random()
    cfg = TracerConfig(parser=argparse.ArgumentParser())
    cfg.NVS_DATASET_PATH = data
    cfg.OUTPUT_FOLDER_SUFFIX = os.path.relpath(output, Path("_output").resolve())
    cfg.DATASET_IS_SYNTHETIC = cfg.RECORD_TRAINING_TRACE = True
    cfg.SAVE_ITER0_RENDERS = cfg.SAVE_FINAL_TSDF = False
    cfg.ITERATION = iterations
    cfg.LOSS_NORMAL_SUPERVISION, cfg.LOSS_NORMAL_CONSISTENCY = .5, .05
    cfg.process()
    # The final geometry PLY and trace are sufficient. Full material export needs oracle AOVs.
    cfg.ITERATIONS_TO_EVALUATE = []
    views = EAGNvsDataset.LoadBlenderTransformsJson(cfg, manifest, frame_names=names, geometry_only=True)
    for view in views:
        d = view.gt_image_depth[:1]
        valid = (d>0)&(d<150)
        view.gt_image_depth = torch.where(valid,d,0)
        view.gt_image_alpha = valid.float()
    train = EAGNvsDataset(train_set_cameras=views,test_set_cameras=[])
    spec = importlib.util.spec_from_file_location("eag_stage0", Path("0-radiant-scene-reconstruction.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    start = time.monotonic()
    module.main(cfg,train)
    ply = output/f"iter{iterations}-plys"/"optimized-2d-gaussians.ply"
    trace = json.loads((output/"training-trace.json").read_text())
    save(output/"receipt.json",dict(views=names,train_fields=["RGB","depth","normal","binary emission","depth-valid alpha"],
        seed="official setup_torch_and_random",iterations=iterations,wall_seconds=time.monotonic()-start,
        geometry_inputs_sha256=sha256(ledger_path),
        geometry=str(ply),geometry_sha256=sha256(ply),input_points_sha256=sha256(data/"points3d.ply"),
        pose_sha256=sha256(manifest),trace_sha256=sha256(output/"training-trace.json"),
        matched_train_count=len(views),trace_records=len(trace),code_commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        device=torch.cuda.get_device_name(),torch=torch.__version__))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--mode", choices=("train","verify-stage","verify-full"), default="train")
    parser.add_argument("--iterations", type=int, default=30000)
    args = parser.parse_args()
    root = args.dataset.resolve()
    if args.mode == "verify-full":
        return verify_full(root)
    if args.output is None:
        parser.error("--output is required for train and verify-stage")
    output = args.output.resolve()
    if args.mode == "verify-stage":
        return verify_stage(root, output, args.iterations)
    train(root, output, args.iterations)


if __name__=="__main__":
    main()
