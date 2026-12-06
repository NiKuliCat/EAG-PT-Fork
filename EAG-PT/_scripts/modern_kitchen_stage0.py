"""Reconstruct the shared EAG geometry exclusively from released A training observations."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import time

import torch

from libraries.classes import EAGNvsDataset
from libraries.configs import TracerConfig
from libraries.utilities import setup_torch_and_random
from _scripts.kitchen_render_comparison import save, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("dataset", "output"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=30000)
    args = parser.parse_args()
    root, output = args.dataset.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    data = root/"loaders/A_train"
    names = json.loads((root/"splits.json").read_text())["train"]
    manifest = data/"transforms.json"
    if len(set(names))!=32 or [f["file_name"] for f in json.loads(manifest.read_text())["frames"]]!=names:
        raise ValueError("Stage 0 requires all 32 A training poses")
    input_receipt = json.loads((root/"ab-inputs.json").read_text())
    for rel, digest in input_receipt["files"].items():
        if sha256(root/rel)!=digest: raise ValueError("Damaged AB input: "+rel)
    setup_torch_and_random()
    cfg = TracerConfig(parser=argparse.ArgumentParser())
    cfg.NVS_DATASET_PATH = data
    cfg.OUTPUT_FOLDER_SUFFIX = os.path.relpath(output, Path("_output").resolve())
    cfg.DATASET_IS_SYNTHETIC = cfg.RECORD_TRAINING_TRACE = True
    cfg.SAVE_ITER0_RENDERS = cfg.SAVE_FINAL_TSDF = False
    cfg.ITERATION = args.iterations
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
    ply = output/f"iter{args.iterations}-plys"/"optimized-2d-gaussians.ply"
    trace = json.loads((output/"training-trace.json").read_text())
    save(output/"receipt.json",dict(views=names,train_fields=["RGB","depth","normal","binary emission","depth-valid alpha"],
        seed="official setup_torch_and_random",iterations=args.iterations,wall_seconds=time.monotonic()-start,
        geometry=str(ply),geometry_sha256=sha256(ply),input_points_sha256=sha256(data/"points3d.ply"),
        pose_sha256=sha256(manifest),trace_sha256=sha256(output/"training-trace.json"),
        matched_train_count=len(views),trace_records=len(trace),code_commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        device=torch.cuda.get_device_name(),torch=torch.__version__))


if __name__=="__main__":
    main()
