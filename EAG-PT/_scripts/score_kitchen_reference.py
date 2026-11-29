"""Rescore both Kitchen 400-step A8 arms against a registered, same-source reference pair."""
import argparse
from pathlib import Path

from _scripts.kitchen_render_comparison import LABELS, PLY, match_targets, save, score_a8, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", dest="output", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, default=Path("data/dataset-kitchen"))
    parser.add_argument("--paired-root", type=Path, required=True)
    parser.add_argument("--scores-out", type=Path, required=True)
    args = parser.parse_args()
    references = {scenario: match_targets(args.dataset, args.paired_root / variant, "Image")
                  for scenario, variant in ((0, "original"), (100, "relit"))}
    result = score_a8(args, references=references)
    measure = "denoised_psnr"
    delta = result["render"]["100"]["mean"][measure] - result["aov"]["100"]["mean"][measure]
    save(args.scores_out, {
        "scores": result,
        "relit_denoised_psnr_delta_db": delta,
        "relit_noninferiority_passed": delta >= -0.2,
        "ply_sha256": {arm: sha256(args.output / arm / PLY) for arm in LABELS},
        "reference_sha256": {scenario: {f: sha256(p) for f, p in files.items()}
                             for scenario, files in references.items()},
    })


if __name__ == "__main__":
    main()
