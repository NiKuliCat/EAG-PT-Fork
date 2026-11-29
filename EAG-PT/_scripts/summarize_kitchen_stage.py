"""Export the paired Kitchen stage results without embedding ray lists or absolute paths."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def sequence_hash(value):
    payload = json.dumps(value, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def relative(path, root):
    # Preserve worktree-relative paths, including inputs from a sibling experiment.
    # For external assets use their basename and their recorded SHA-256.
    path = Path(os.path.abspath(root / path))
    if path.is_relative_to(root.parent.parent):
        return os.path.relpath(path, root).replace(os.sep, "/")
    return path.name


def clean_paths(value, root):
    if isinstance(value, dict):
        return {k: clean_paths(v, root) for k, v in value.items()}
    if isinstance(value, list):
        return [clean_paths(v, root) for v in value]
    if isinstance(value, str) and Path(value).is_absolute():
        return relative(value, root)
    return value


def summarize_training(arm):
    t = dict(arm["training"])
    sequence = t.pop("camera_sequence")
    pool = t.pop("train_pool", [])
    sources = t.pop("batch_sources", [])
    digests = t.pop("batch_digests", [])
    steps = t["iterations"]
    samples = t.pop("loss_samples")
    if len(sequence) != steps or [s["iteration"] for s in samples] != list(range(1, steps + 1)):
        raise ValueError("Incomplete camera or loss sequence.")
    if (sources or digests) and not len(sources) == len(digests) == steps:
        raise ValueError("Incomplete ray batch sequence.")
    counts = Counter(name for batch in sources for name in batch) if sources else Counter(sequence)
    summary = {
        "camera_sequence_sha256": sequence_hash(sequence),
        "train_pool_sha256": sequence_hash(pool) if pool else None,
        "train_pool_count": len(pool) if pool else None,
        "unique_cameras_visited": len(counts),
        "camera_visits": sum(counts.values()),
        "min_visits_per_pool_camera": min(counts[name] for name in pool) if pool else None,
        "max_visits_per_camera": max(counts.values()),
        "batch_sources_sha256": sequence_hash(sources) if sources else None,
        "batch_digests_sha256": sequence_hash(digests) if digests else None,
    }
    keys = [k for k in samples[0] if k != "iteration"]
    t["loss_curves"] = {k: [s[k] for s in samples] for k in keys}
    t["sampling"] = summary
    return dict(checkpoint_sha256=arm["sha256"], frozen_max_abs_delta=arm["frozen_max_abs_delta"], **t)


def environment(path):
    env = {}
    for line in path.read_text().splitlines():
        fields = line.split()
        if line.startswith("Python "):
            env["python"] = line.split(maxsplit=1)[1]
        elif re.fullmatch(r"[0-9a-f]{64}", fields[0] if fields else ""):
            env["tracer_sha256"] = fields[0]
        elif len(fields) == 3 and ".so" in fields[-1]:
            env["pytorch"], env["pytorch_cuda"] = fields[:2]
        elif line.startswith("NVIDIA ") and "," in line:
            env["gpu_driver_memory"] = line
        elif line.startswith("Cuda compilation tools, "):
            env["nvcc"] = line
    return env


def summarize_run(folder, root):
    # Full gate results can be absent when a candidate fails screening.
    scores = folder / "scores.json"
    config = read(folder / "experiment.json")
    manifest = folder / "input-sha256.txt"
    identities = {}
    for line in manifest.read_text().splitlines():
        digest, name = line.split(None, 1)
        if Path(name).suffix in (".json", ".ply"):
            identities[relative(name, root)] = digest
    arms = {k: summarize_training(v) for k, v in read(folder / "training-check.json").items()}
    if arms["aov"]["sampling"] != arms["render"]["sampling"]:
        raise ValueError(f"Paired sampling differs in {folder.name}")
    return {
        "directory": relative(folder, root), "commit": (folder / "code-commit.txt").read_text().strip(),
        "configuration": clean_paths(config, root), "input_manifest_sha256": file_hash(manifest),
        "input_identities": identities, "environment": environment(folder / "environment.txt"),
        "training": arms, "heldout": clean_paths(read(folder / "heldout.json"), root),
        "screen": read(folder / "screen.json"), "scores": read(scores) if scores.exists() else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path("."), help="Linux EAG-PT runtime directory")
    parser.add_argument("--pure", type=Path, action="append", required=True, help="Material-only screen, repeatable")
    parser.add_argument("--short", type=Path, required=True)
    parser.add_argument("--long", type=Path)
    parser.add_argument("--fit", type=Path, required=True)
    parser.add_argument("--independent", type=Path, help="Evaluation JSON of four additional held-out cameras")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.run_dir.resolve()
    pure = [summarize_run(root / p, root) for p in args.pure]
    short = summarize_run(root / args.short, root)
    long_run = summarize_run(root / args.long, root) if args.long else None
    fit_path = root / args.fit
    fit = clean_paths(read(fit_path), root)
    fit["source_file_sha256"] = file_hash(fit_path)
    fit["source_file"] = relative(fit_path, root)
    for run in [short] + ([long_run] if long_run else []):
        calibration = run["configuration"].get("cache_calibration")
        if calibration and calibration["sha256"] != fit["source_file_sha256"]:
            raise ValueError(f"Fit SHA-256 mismatch in {run['directory']}")
    independent = None
    if args.independent:
        independent_path = root / args.independent
        independent = clean_paths(read(independent_path), root)
        reference = long_run or short
        frames = set(independent["held_out_frames"])
        if len(frames) != 4 or frames.intersection(reference["heldout"]["held_out_frames"]):
            raise ValueError("Four additional held-out cameras must be distinct from the screening cameras.")
        for label, arm in independent["metrics"].items():
            if set(arm["per_view"]) != frames:
                raise ValueError(f"Incomplete independent view results for {label}.")
        independent["source_file_sha256"] = file_hash(independent_path)
        independent["source_file"] = relative(independent_path, root)
    result = dict(
        loss_curve_index="position 0 corresponds to training step 1",
        sampling_digest_encoding="SHA-256 of compact UTF-8 JSON arrays, in recorded order",
        pure=pure, short=short, long=long_run, fit=fit, independent=independent,
    )
    output = root / args.output
    payload = json.dumps(result, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    with output.open("x", encoding="utf-8") as stream:
        stream.write(payload + "\n")
    print(f"Wrote {output.name} ({output.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
