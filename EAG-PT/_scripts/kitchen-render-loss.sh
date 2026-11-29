#!/usr/bin/env bash
# Run from a clean experiment worktree with the compiled tracer on PYTHONPATH.
set -euo pipefail
cd "$(dirname "$0")/.."
initial=${1:?Provide the Kitchen 400-step AOV-only PLY}
tag=${2:?Provide a unique output name}
steps=${3:?Choose 1 (smoke), 30 or 400}
[[ $tag =~ ^[[:alnum:]_.-]+$ && $tag != . && $tag != .. ]]
[[ $steps == 1 || $steps == 30 || $steps == 400 ]]
dataset=data/dataset-kitchen
out="_output/$tag"
ply=optimized-2d-gaussians_pbr_ar.ply
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
mkdir -p _output
mkdir "$out"
exec > >(tee "$out/run.log") 2>&1
set -x
git rev-parse HEAD > "$out/code-commit.txt"
[[ $(sha256sum "$initial" | cut -d' ' -f1) == b15031264a8a846bd3e34b81f282eb5d298bd39f72c479b266a5c7571546f599 ]]
{
  sha256sum "$initial" "$dataset/transforms.json" _data/Blender/kitchen-relighted/transforms.json \
    _output/Blender-assets-lightball_0-radiant/iter30000-plys/optimized-2d-gaussians.ply
  for frame in 0001 0105 0201 0305 0040 0120 0240 0320; do
    sha256sum "$dataset"/{Image,Depth,Normal,Emit,BaseColor,Roughness,Metallic}/"$frame"-*.exr
  done
  sha256sum _data/Blender/kitchen-relighted/Radiance-exr/{0040,0120,0240,0320}-0001.exr
} > "$out/input-sha256.txt"
{
  python --version
  python -c 'import torch,eag_pt_tracer_optix as e; print(torch.__version__,torch.version.cuda,e.__file__)'
  sha256sum "$(python -c 'import torch,eag_pt_tracer_optix as e; print(e.__file__)')"
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
  nvcc --version
} > "$out/environment.txt"
for label in aov render; do
  weight=0
  probe=false
  if [[ $label == render ]]; then
    weight=0.01
    if [[ $steps == 1 ]]; then probe=true; fi
  fi
  mkdir "$out/$label"
  python 2-pbr-material-recovery.py --PBR_ENABLED true --DATASET_IS_SYNTHETIC true \
    --NVS_DATASET_PATH "$dataset" --EAG_PLY_PATH "$initial" --PBR_STAGE 1 \
    --PBR_ITERATIONS "$steps" --PBR_TRAIN_FRAME_IDS 1,105,201,305 --PBR_SPP 16 \
    --LEARNING_RATE_ALBEDO 0.005 --LEARNING_RATE_ROUGHNESS 0.005 --PBR_LAMBDA_SMOOTH 0 \
    --PBR_LAMBDA_RENDER "$weight" --PBR_CHECK_RENDER_GRADIENT "$probe" \
    --OUTPUT_FOLDER_SUFFIX "$tag/$label" > "$out/$label/train.log" 2>&1
done
compare=(python -m _scripts.kitchen_render_comparison)
"${compare[@]}" check "$out" "$initial" "$steps"
if [[ $steps == 1 ]]; then exit 0; fi
"${compare[@]}" evaluate "$out" "$initial" "$steps" > "$out/evaluation.log" 2>&1
for label in aov render; do
  mkdir -p "logs/$tag/$label"
  for scenario in 0 100; do
    bash _scripts/pbr-p4-validation.sh "$dataset" "$out/$label/$ply" \
      64 7 "$scenario" "$tag/$label/s$scenario" true true false 0.01 40,120,240,320
  done
done
"${compare[@]}" score "$out" "$initial" "$steps" > "$out/scoring.log" 2>&1
