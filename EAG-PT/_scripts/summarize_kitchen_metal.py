"""Publish the compact Kitchen Metallic results and training/held-out figure from run receipts."""
import argparse
import json
from pathlib import Path

import numpy as np

from _scripts.kitchen_render_comparison import save, sha256


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def compact(run):
    summary = read(run / "summary.json")
    settings = read(run / "setup.json")
    steps = read(run / "steps.json")
    if len(steps) != summary["steps"] or [s["camera"] for s in steps] != settings["sequence"]:
        raise ValueError(f"Inconsistent learning trace in {run}")
    selected = ("mae_gt_positive", "mae_gt_negative", "balanced_mae", "mae", "recall", "precision", "iou",
                "gt_positive_pixels", "gt_negative_pixels")
    def metrics(data):
        return {k: data.get(k) for k in selected}
    for split in ("train", "heldout8", "heldout50"):
        summary[split] = {
            label: {"pooled": metrics(row["aggregate"]), "by_training_strata": {
                group: metrics(stats) for group, stats in row["strata"].items()}}
            for label, row in summary[split].items()}
    summary["camera_sequence"] = settings["sequence"]
    summary["seconds_per_step_median"] = float(np.median([s["seconds"] for s in steps]))
    summary["low_high_positive_cutoff"] = settings["cutoff"]
    summary["stage1_checkpoint_path"] = settings["checkpoint"]
    summary["per_view_receipt_sha256"] = sha256(run / "per-view.json")
    return summary, steps


def plot(runs, traces, destination):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.4), gridspec_kw={"width_ratios": (1.32, 1)})
    colors = ("#344759", "#90a4b2", "#277a87", "#c36a32")
    loss = np.array([s["loss"] for s in traces[400]])
    axes[0].plot(np.arange(1, len(loss)+1), loss, color="#a7bec0", linewidth=.72, label="Each step")
    axes[0].plot(np.arange(15, len(loss)+1), np.convolve(loss, np.ones(15)/15, "valid"),
                 color="#196d76", linewidth=2., label="15-step mean")
    axes[0].set(xlabel="Independent 400-step run", ylabel="Per-view class-balanced Smooth L1", title="Training loss")
    axes[0].legend(frameon=False, fontsize=9)
    metrics = ("mae_gt_positive", "mae_gt_negative", "iou")
    data = [runs[30]["heldout50"]["stage1"]["pooled"], runs[30]["heldout50"]["init_005"]["pooled"],
            runs[30]["heldout50"]["fitted"]["pooled"], runs[400]["heldout50"]["fitted"]["pooled"]]
    x=np.arange(len(metrics))
    for idx, (label, group) in enumerate(zip(("Stage 1", "Init 0.05", "30 steps", "400 steps"), data)):
        axes[1].bar(x+(idx-1.5)*.20,[group[k] for k in metrics], width=.19, color=colors[idx], label=label)
    axes[1].set_xticks(x, ["Metal MAE", "Nonmetal MAE", "Metal IoU"])
    axes[1].set(ylim=(0,1.05), title="50 held-out views")
    axes[1].legend(frameon=False, fontsize=8, ncol=2)
    for axis in axes:
        axis.spines[["top","right"]].set_visible(False)
        axis.set_axisbelow(True)
        axis.grid(axis="y", linewidth=.55, color="#d9e2e5")
    fig.suptitle("Kitchen   /   Metallic-only recovery", x=.065, ha="left", fontsize=16)
    fig.tight_layout()
    fig.savefig(destination, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for opt in ("short", "long", "a8", "out", "plot"):
        p.add_argument("--"+opt, type=Path, required=True)
    args=p.parse_args()
    if args.out.exists() or args.plot.exists():
        p.error("Choose new output paths for both artifacts")
    runs,traces={},{}
    for budget,path in ((30,args.short),(400,args.long)):
        runs[budget], traces[budget] = compact(path)
    a,b = runs[30],runs[400]
    if a["source_sha256"] != b["source_sha256"] or not a["training_gate"]["passed"] or (
            a["camera_sequence"] != b["camera_sequence"][:30] or len(set(b["camera_sequence"][:350])) != 350):
        raise ValueError("The two runs do not satisfy the independent training protocol")
    a8 = read(args.a8)
    if a8["checkpoint_sha256"] != b["output_sha256"] or a8["protocol_sha256"] != b["protocol_sha256"]:
        raise ValueError("A8 scores were not produced for the final verified checkpoint")
    plot(runs,traces,args.plot)
    save(args.out, {"budgets": runs, "adopt": a8["adopt"], "render_scenes": a8["scenes"],
                    "render_per_view": a8["per_view"], "render_receipt_sha256": sha256(args.a8),
                    "figure_sha256": sha256(args.plot), "linux_output_root": "/home/slam/EAG-PT/Kitchen-render-loss/EAG-PT/_output",
                    "linux_budget_directories": ["kitchen-metallic-v1-30","kitchen-metallic-v1-400"]})


if __name__ == "__main__":
    main()
