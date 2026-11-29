"""Export per-view relighting decisions and a diagnostic plot from completed paired runs."""
import argparse
import json
from pathlib import Path

from _scripts.kitchen_render_comparison import save, sha256


REGIONS = ("full", "outside", "window_background_core", "window_background_transition",
           "window_surface_transition", "neighbor_surface", "relit_emitter", "metal", "bright_glossy_proxy")


def group_stats(group):
    if group is None:
        return None
    stats = {k: group[k] for k in ("frame_ids", "core_mae_ratio", "outside_psnr_delta_db", "checks", "passed",
                                   "outside_psnr_drop_over_0p2db", "worst_full_mae_delta_first")}
    stats["original_full"] = group["original_full"]
    for arm in ("baseline", "candidate"):
        stats[arm] = {}
        for mode, result in group[arm].items():
            stats[arm][mode] = {k: v for k, v in result.items() if k != "region"}
            stats[arm][mode]["regions"] = {k: result["region"][k] for k in REGIONS}
    return stats


def view_stats(row):
    result = {"source_camera": row["source_camera"], "original_denoised": row["original_full"]["denoised"]}
    for arm in ("baseline", "candidate"):
        clean = row[arm]["denoised"]
        result[arm] = {k: clean[k] for k in ("full_psnr", "outside_psnr", "lpips", "hdr_flip", "response_full_mae")}
        result[arm]["noisy_psnr"] = row[arm]["noisy"]["full_psnr"]
        result[arm]["noisy_full_mae"] = row[arm]["noisy"]["region"]["full"]["mae"]
        result[arm]["linear_mae"] = {k: clean["region"][k]["mae"] for k in REGIONS}
    result["pixels"] = {k: row["baseline"]["denoised"]["region"][k]["pixels"] for k in REGIONS}
    return result


def figure(experiments, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex="col", sharey="row", constrained_layout=True)
    for col, (key, title) in enumerate((("test50", "Original light-ball position / 50 cameras"),
                                        ("newlight", "Second light-ball position / 8 cameras"))):
        data = experiments[key]
        top, bottom = axes[:, col]
        top.set_title(title)
        seen = data["groups"]["seen"]
        seen_ids = set(seen["frame_ids"]) if seen else set()
        for known, color, marker, label in ((False, "#006b77", "o", "other cameras"),
                                             (True, "#b34a2c", "s", "prior diagnostic cameras")):
            values = sorted((int(i), v) for i, v in data["per_view"].items() if (int(i) in seen_ids) == known)
            if not values:
                continue
            x = [i for i, _ in values]
            for ax, field in ((top, "full_psnr"), (bottom, "outside_psnr")):
                ax.scatter(x, [v["candidate"][field] - v["baseline"][field] for _, v in values],
                           color=color, marker=marker, label=label, s=24, zorder=3)
        for ax in (top, bottom):
            ax.axhline(0, color="0.5", linewidth=.8)
            ax.grid(axis="y", alpha=.22)
        bottom.axhline(-.2, color="#ac3434", ls="--", lw=1.2, label="-0.2 dB reference")
        bottom.set_xlabel("Original camera ID")
        top.legend(loc="best", frameon=False, fontsize=8)
    axes[0, 0].set_ylabel("Full image PSNR change (dB)")
    axes[1, 0].set_ylabel("Outside old emitter PSNR change (dB)")
    axes[1, 0].legend(handles=[axes[1, 0].lines[-1]], loc="best", frameon=False, fontsize=8)
    fig.suptitle("Kitchen aperture clipping / paired 64-SPP denoised relighting", fontsize=15)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--plot", type=Path, required=True)
    args = parser.parse_args()
    if args.metrics.exists() or args.plot.exists():
        parser.error("Choose new files for both published artifacts")
    experiments = {}
    for key, filename, size, spp in (("test50", "test50-score.json", 50, 64), ("newlight", "newlight-score.json", 8, 64),
                                      ("representative", "representative-score.json", 1, 1024)):
        path = args.run / filename
        data = json.loads(path.read_text(encoding="utf-8"))
        if len(data["per_view"]) != size or data["spp"] != spp:
            raise ValueError(f"Unexpected frame count or sampling budget in {path}")
        experiments[key] = {"source": filename, "sha256": sha256(path), "spp": spp,
                            "groups": {k: group_stats(g) for k, g in data["groups"].items() if k != "primary"},
                            "per_view": {i: view_stats(row) for i, row in data["per_view"].items()}}
    figure(experiments, args.plot)
    save(args.metrics, {"method": data["method"], "plot_sha256": sha256(args.plot), "experiments": experiments})


if __name__ == "__main__":
    main()
