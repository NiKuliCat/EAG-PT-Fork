#!/usr/bin/env bash
set -euo pipefail

usage() {
  echo "Usage: bash _scripts/pbr-stage1-comparison.sh DATASET STAGE0_PLY [ITERATIONS=400] [OUTPUT_PREFIX] [SMOOTH_WEIGHT=0.05] [FRAMES=40,120,240,320]"
}

if [[ "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi
if (( $# < 2 || $# > 6 )); then
  usage >&2
  exit 2
fi

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$script_dir/.."

dataset=$1
stage0_ply=$2
iterations=${3:-400}
prefix=${4:-kitchen-pbr-stage1-$(date +%Y%m%d-%H%M%S)}
smooth_weight=${5:-0.05}
frames=${6:-40,120,240,320}

if [[ ! -f "$dataset/transforms.json" || ! -s "$stage0_ply" ]]; then
  printf 'Required inputs: %s and %s (use the original Stage 0 PLY).\n' "$dataset/transforms.json" "$stage0_ply" >&2
  exit 2
fi
if [[ ! "$iterations" =~ ^[1-9][0-9]*$ || ! "$prefix" =~ ^[[:alnum:]][[:alnum:]_.-]*$ ]]; then
  echo "ITERATIONS must be a positive integer and OUTPUT_PREFIX must be a single directory name." >&2
  exit 2
fi

# Check the selected Kitchen views before starting either training run.
python - "$dataset" "$smooth_weight" "$frames" <<'PY'
import json
import math
import sys
from pathlib import Path

dataset = Path(sys.argv[1])
try:
    weight = float(sys.argv[2])
    ids = [int(value) for value in sys.argv[3].split(",")]
except ValueError as exc:
    raise SystemExit("Expected a positive smooth weight and comma-separated frame IDs.") from exc
if not math.isfinite(weight) or weight <= 0:
    raise SystemExit("SMOOTH_WEIGHT must be finite and strictly positive.")
if any(value < 0 for value in ids) or len(set(ids)) != len(ids):
    raise SystemExit("FRAMES must contain unique nonnegative frame IDs.")

names = [frame["file_name"] for frame in json.loads((dataset / "transforms.json").read_text())["frames"]]
held_out = {}
for name in names[::8]:
    prefix = name.replace("\\", "/").rsplit("/", 1)[-1].split("-", 1)[0]
    if prefix.isdecimal() and int(prefix) in ids:
        frame_id = int(prefix)
        if frame_id in held_out:
            raise SystemExit(f"Held-out frame ID {frame_id} is ambiguous.")
        held_out[frame_id] = name
if missing := set(ids) - held_out.keys():
    raise SystemExit(f"Missing held-out Kitchen frame IDs: {sorted(missing)}")
print("Held-out frames:", ", ".join(held_out[frame_id] for frame_id in ids))
PY

output="_output/$prefix"
mkdir -p _output
if ! mkdir "$output"; then
  printf 'Cannot create a new comparison directory: %s\n' "$output" >&2
  exit 1
fi

git rev-parse HEAD >"$output/code-commit.txt"
{
  printf 'dataset=%s\nstage0_ply=%s\niterations=%s\n' "$dataset" "$stage0_ply" "$iterations"
  printf 'stage=1\nseed=0\nroughness_smooth_weight=%s\neval_frames=%s\n' "$smooth_weight" "$frames"
  sha256sum -- "$dataset/transforms.json" "$stage0_ply"
  sha256sum -- 2-pbr-material-recovery.py libraries/{classes,configs,pbr_roughness}.py \
    _scripts/{pbr-stage1-comparison.sh,evaluate-pbr-stage1.py}
  git status --short -- 2-pbr-material-recovery.py libraries _scripts ../EAG-PT-tracer
  python --version
  if command -v nvidia-smi >/dev/null; then
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
  fi
  if command -v nvcc >/dev/null; then
    nvcc --version
  fi
  python - <<'PY'
import hashlib

import torch
import eag_pt_tracer_optix as optix

if not torch.cuda.is_available():
    raise SystemExit("Stage 1 comparison requires a CUDA-enabled PyTorch environment.")
print(f"torch={torch.__version__} cuda={torch.version.cuda} device={torch.cuda.get_device_name(0)}")
print(f"tracer={optix.__file__}")
with open(optix.__file__, "rb") as tracer:
    print(f"tracer_sha256={hashlib.file_digest(tracer, 'sha256').hexdigest()}")
PY
} 2>&1 | tee "$output/config.txt"

train_variant() {
  local label=$1 weight=$2
  local directory="$output/$label"
  mkdir "$directory"
  local command=(
    python 2-pbr-material-recovery.py
    --PBR_ENABLED true --DATASET_IS_SYNTHETIC true
    --NVS_DATASET_PATH "$dataset" --EAG_PLY_PATH "$stage0_ply"
    --PBR_STAGE 1 --PBR_ITERATIONS "$iterations" --PBR_LAMBDA_SMOOTH "$weight"
    --OUTPUT_FOLDER_SUFFIX "$prefix/$label"
  )
  {
    printf '#!/usr/bin/env bash\n'
    printf '%q ' "${command[@]}"
    printf '\n'
  } >"$directory/command.sh"
  "${command[@]}" 2>&1 | tee "$directory/train.log"
  if [[ ! -s "$directory/optimized-2d-gaussians_pbr_ar.ply" || ! -s "$directory/pbr-training.json" ]]; then
    printf 'Missing Stage 1 checkpoint or training metrics in %s.\n' "$directory" >&2
    return 1
  fi
}

train_variant aov-only 0
train_variant roughness-smooth "$smooth_weight"

PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" python _scripts/evaluate-pbr-stage1.py \
  "$dataset" "$output/aov-only/optimized-2d-gaussians_pbr_ar.ply" \
  "$output/roughness-smooth/optimized-2d-gaussians_pbr_ar.ply" \
  "$output/comparison.json" --frames "$frames" --iterations "$iterations" \
  --smooth-weight "$smooth_weight" 2>&1 | tee "$output/evaluation.log"
