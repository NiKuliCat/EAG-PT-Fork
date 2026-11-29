#!/usr/bin/env bash
# screen trains and evaluates the pair; a8 continues a screened run using its saved inputs.
set -euo pipefail
cd "$(dirname "$0")/.."
initial=${1:?Provide the Kitchen 400-step AOV-only PLY}
tag=${2:?Provide a unique output name}
steps=${3:?Provide the number of training steps}
shift 3
[[ $tag =~ ^[[:alnum:]_.-]+$ && $tag != . && $tag != .. && $steps =~ ^[1-9][0-9]*$ ]]
phase=full
dataset=data/dataset-kitchen
relit=_data/kitchen-same-source/relit
train_frames=1,105,201,305
space=pq
weight=0.01
lr=0.005
spp=16
bound=0
parameterization=logits
cache_calibration=""
batch_views=1
while (( $# )); do
  case "$1" in
    --phase) phase=$2 ;;
    --dataset) dataset=$2 ;;
    --relit) relit=$2 ;;
    --train-frames) train_frames=$2 ;;
    --space) space=$2 ;;
    --weight) weight=$2 ;;
    --lr) lr=$2 ;;
    --spp) spp=$2 ;;
    --bound) bound=$2 ;;
    --parameterization) parameterization=$2 ;;
    --cache-calibration) cache_calibration=$2 ;;
    --batch-views) batch_views=$2 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
  shift 2
done
[[ $phase == full || $phase == screen || $phase == a8 ]]
out="_output/$tag"
ply=optimized-2d-gaussians_pbr_ar.ply
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
mkdir -p _output
if [[ $phase == a8 ]]; then
  test -s "$out/heldout.json"
  # A second invocation can use just INITIAL TAG STEPS --phase a8.
  if [[ -f "$out/experiment.json" ]]; then
    dataset=$(python -c 'import json,sys;print(json.load(open(sys.argv[1]))["dataset"])' "$out/experiment.json")
    relit=$(python -c 'import json,sys;print(json.load(open(sys.argv[1]))["relit"])' "$out/experiment.json")
  fi
  exec 9>"$out/.a8.lock"
  flock -n 9
else
  mkdir "$out"
fi
exec > >(tee -a "$out/run.log") 2>&1
set -x
compare=(python -m _scripts.kitchen_render_comparison)
args=("$out" "$initial" "$steps" --dataset "$dataset" --relit "$relit"
      --train-frames "$train_frames" --space "$space" --weight "$weight" --lr "$lr"
      --spp "$spp" --bound "$bound" --parameterization "$parameterization"
      --batch-views "$batch_views")
if [[ -n "$cache_calibration" ]]; then args+=(--cache-calibration "$cache_calibration"); fi
if [[ $phase != a8 ]]; then
  git rev-parse HEAD > "$out/code-commit.txt"
  [[ $(sha256sum "$initial" | cut -d' ' -f1) == b15031264a8a846bd3e34b81f282eb5d298bd39f72c479b266a5c7571546f599 ]]
  "${compare[@]}" prepare "${args[@]}"
  {
    python --version
    python -c 'import torch,eag_pt_tracer_optix as e; print(torch.__version__,torch.version.cuda,e.__file__)'
    sha256sum "$(python -c 'import torch,eag_pt_tracer_optix as e; print(e.__file__)')"
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
    nvcc --version
  } > "$out/environment.txt"
  for label in aov render; do
    lambda=0
    radius=0
    probe=false
    calibration_args=()
    if [[ $label == render ]]; then
      lambda=$weight
      radius=$bound
      if [[ -n "$cache_calibration" ]]; then
        calibration_args+=(--PBR_CACHE_CALIBRATION "$cache_calibration")
      fi
      if [[ $steps == 1 ]]; then probe=true; fi
    fi
    mkdir "$out/$label"
    python 2-pbr-material-recovery.py --PBR_ENABLED true --DATASET_IS_SYNTHETIC true \
      --NVS_DATASET_PATH "$dataset" --EAG_PLY_PATH "$initial" --PBR_STAGE 1 \
      --PBR_ITERATIONS "$steps" --PBR_TRAIN_FRAME_IDS "$train_frames" --PBR_SPP "$spp" \
      --LEARNING_RATE_ALBEDO "$lr" --LEARNING_RATE_ROUGHNESS "$lr" --PBR_LAMBDA_SMOOTH 0 \
      --PBR_LAMBDA_RENDER "$lambda" --PBR_CHECK_RENDER_GRADIENT "$probe" \
      --PBR_RENDER_SPACE "$space" --PBR_MATERIAL_STEP_BOUND "$radius" \
      --PBR_RAY_BATCH_VIEWS "$batch_views" "${calibration_args[@]}" \
      --PBR_MATERIAL_PARAMETERIZATION "$parameterization" \
      --OUTPUT_FOLDER_SUFFIX "$tag/$label" > "$out/$label/train.log" 2>&1
  done
  "${compare[@]}" check "${args[@]}"
  if [[ $steps == 1 ]]; then exit 0; fi
  "${compare[@]}" evaluate "${args[@]}" > "$out/evaluation.log" 2>&1
  if [[ $phase == screen ]]; then cat "$out/screen.json"; exit 0; fi
fi
if [[ -s "$out/scores.json" ]]; then exit 0; fi
for label in aov render; do
  mkdir -p "logs/$tag/$label"
  for scenario in 0 100; do
    scenario_tag="$tag/$label/s$scenario"
    if [[ -f "_output/$scenario_tag/.a8-complete" ]]; then continue; fi
    # Keep evidence from an interrupted attempt and retry the missing scenario.
    backup=".interrupted-$(date +%s)-$$"
    if [[ -d "_output/$scenario_tag" ]]; then mv "_output/$scenario_tag" "_output/$scenario_tag$backup"; fi
    if [[ -f "logs/$scenario_tag.log" ]]; then mv "logs/$scenario_tag.log" "logs/$scenario_tag$backup.log"; fi
    bash _scripts/pbr-p4-validation.sh "$dataset" "$out/$label/$ply" \
      64 7 "$scenario" "$scenario_tag" true true false 0.01 40,120,240,320
    touch "_output/$scenario_tag/.a8-complete"
  done
done
"${compare[@]}" score "${args[@]}" > "$out/scoring.log" 2>&1
