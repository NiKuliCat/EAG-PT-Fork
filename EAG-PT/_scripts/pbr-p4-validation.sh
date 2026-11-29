#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}/.."

DATASET_PATH="${1:-data/dataset-kitchen}"
PLY_PATH="${2:-_output/pbr-stage2-full/optimized-2d-gaussians_pbr_arm.ply}"
SPP="${3:-1}"
BOUNCE_LIMIT="${4:-1}"
SCENARIO="${5:-0}"
OUTPUT_SUFFIX="${6:-pbr-p4-spp${SPP}-bounce${BOUNCE_LIMIT}-scenario${SCENARIO}}"
EXCLUDE_SHADOW_SOURCE="${7:-true}"
EXCLUDE_SHADOW_TARGET="${8:-true}"
USE_RUSSIAN_ROULETTE="${9:-false}"
SHADOW_TMIN="${10:-0.00001}"
FRAME_IDS="${11:-}"
KITCHEN_LIGHTBALL_CENTER="${12:-1,0,2.25}"
USE_LEGACY_DATASET="${13:-false}"
KITCHEN_WINDOW_CLIP="${14:-false}"

GIT_COMMIT="$(git rev-parse HEAD)"
GIT_STATUS="$(git status --short)"

LOG_PATH="logs/${OUTPUT_SUFFIX}.log"
OUTPUT_PATH="_output/${OUTPUT_SUFFIX}"

if [[ ! -d "${DATASET_PATH}" ]]; then
  echo "Dataset directory does not exist: ${DATASET_PATH}" >&2
  exit 1
fi
if [[ ! -f "${PLY_PATH}" ]]; then
  echo "Stage 2 PLY does not exist: ${PLY_PATH}" >&2
  exit 1
fi
if [[ -e "${LOG_PATH}" || -e "${OUTPUT_PATH}" ]]; then
  echo "Refusing to overwrite an existing P4 experiment: ${OUTPUT_SUFFIX}" >&2
  exit 1
fi

mkdir -p logs

{
  echo "P4 validation metadata"
  echo "git_commit=${GIT_COMMIT}"
  echo "git_status_begin"
  if [[ -n "${GIT_STATUS}" ]]; then
    echo "${GIT_STATUS}"
  else
    echo "clean"
  fi
  echo "git_status_end"
  echo "dataset_path=${DATASET_PATH}"
  echo "ply_path=${PLY_PATH}"
  echo "spp=${SPP}"
  echo "bounce_limit=${BOUNCE_LIMIT}"
  echo "scenario=${SCENARIO}"
  echo "exclude_shadow_source=${EXCLUDE_SHADOW_SOURCE}"
  echo "exclude_shadow_target=${EXCLUDE_SHADOW_TARGET}"
  echo "use_russian_roulette=${USE_RUSSIAN_ROULETTE}"
  echo "shadow_tmin=${SHADOW_TMIN}"
  echo "requested_frame_ids=${FRAME_IDS}"
  echo "kitchen_lightball_center=${KITCHEN_LIGHTBALL_CENTER}"
  echo "kitchen_window_clip=${KITCHEN_WINDOW_CLIP}"
  echo "use_legacy_dataset=${USE_LEGACY_DATASET}"
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
  nvcc --version
  python --version
  python -c "import torch; print(f'torch={torch.__version__} cuda_available={torch.cuda.is_available()} device={torch.cuda.get_device_name(0)}')"
} 2>&1 | tee "${LOG_PATH}"

python editing-and-rendering.py \
  --PBR_ENABLED true \
  --PBR_USE_LEGACY_DATASET "${USE_LEGACY_DATASET}" \
  --DATASET_IS_SYNTHETIC true \
  --NVS_DATASET_PATH "${DATASET_PATH}" \
  --EAG_PLY_PATH "${PLY_PATH}" \
  --I_SCENE_EDITING_SCENARIO "${SCENARIO}" \
  --PBR_PT_SPP "${SPP}" \
  --PBR_PT_BOUNCE_LIMIT "${BOUNCE_LIMIT}" \
  --PBR_PT_USE_DISNEY_SAMPLING true \
  --PBR_PT_USE_NEE true \
  --PBR_PT_USE_MIS true \
  --PBR_PT_EXCLUDE_SHADOW_SOURCE "${EXCLUDE_SHADOW_SOURCE}" \
  --PBR_PT_EXCLUDE_SHADOW_TARGET "${EXCLUDE_SHADOW_TARGET}" \
  --PBR_PT_SHADOW_TMIN "${SHADOW_TMIN}" \
  --PBR_PT_FRAME_IDS "${FRAME_IDS}" \
  --PBR_KITCHEN_LIGHTBALL_CENTER "${KITCHEN_LIGHTBALL_CENTER}" \
  --PBR_KITCHEN_WINDOW_CLIP "${KITCHEN_WINDOW_CLIP}" \
  --PBR_PT_USE_RUSSIAN_ROULETTE "${USE_RUSSIAN_ROULETTE}" \
  --PBR_PT_RR_START_BOUNCE 3 \
  --PBR_PT_LIGHT_SAMPLES 1 \
  --PBR_PT_EMITTER_THRESHOLD 0.1 \
  --PBR_PT_SAVE_DECOMPOSITION true \
  --PBR_PT_RENDER_NOBOUNCE false \
  --PBR_PT_RENDER_SINGLEBOUNCE false \
  --PBR_PT_RENDER_PATH_TRACING true \
  --OUTPUT_FOLDER_SUFFIX "${OUTPUT_SUFFIX}" \
  2>&1 | tee -a "${LOG_PATH}"

RECORDS_PATH="${OUTPUT_PATH}/2-pathtracing-spp${SPP}/_records.py"
if [[ ! -s "${RECORDS_PATH}" ]]; then
  echo "P4 renderer did not produce ${RECORDS_PATH}" >&2
  exit 1
fi

if grep -Ei '(^|[^[:alpha:]])(nan|inf)([^[:alpha:]]|$)|cuda error|optix.*error|traceback' \
  "${LOG_PATH}"; then
  echo "P4 validation found an error pattern in ${LOG_PATH}" >&2
  exit 1
fi

echo "P4 render completed: _output/${OUTPUT_SUFFIX}"
