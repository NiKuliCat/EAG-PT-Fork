#!/usr/bin/env bash
# Register new poses or render/index GT using the verified native Blender source.
set -euo pipefail
phase=$1
scene=$2
blender=$3
old=$4
previous=$5
root=$6
ref="$root/$scene/reference"
prior="$previous/$scene/native-reference"
dataset=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["inputs"]["dataset"])' "$old/baking-$scene/result.json")
case "$scene" in
    kitchen) blend="$prior/source/kitchen_fix.blend"; render="$ref/render/relit" ;;
    metal-studio) blend="$old/metal-studio-v1/source.blend"; render="$ref/render" ;;
    *) exit 2 ;;
esac
mkdir -p "$ref"
if [[ "$phase" == poses ]]; then
    "$blender" -b "$blend" -t 4 --python-exit-code 1 -P _scripts/baking_holdout.py -- \
        --source-cameras "$dataset/transforms.json" --out "$ref" --seed 20261203 --fraction .37 \
        --min-distance .005 --exclude "$previous/$scene/reference/transforms.json"
    exit
fi
[[ "$phase" == gt && -f "$ref/pose-lock.json" ]]
python - "$prior" "$ref" <<'PY'
import json, sys
from pathlib import Path
old,new = map(Path,sys.argv[1:])
a,b = [json.loads((p/"pose-lock.json").read_text()) for p in (old,new)]
if a["blend_sha256"]!=b["blend_sha256"] or a["original_sha256"]!=b["original_sha256"]:
    raise ValueError("Source changed since replay")
PY
if [[ "$scene" == kitchen ]]; then
    "$blender" -b "$blend" -t 12 --python-exit-code 1 -P _scripts/render_kitchen_source_pair.py -- \
        --cameras "$ref/transforms.json" --output "$ref/render" --states relit --frames $(seq 0 49)
    python - "$prior/fresh/source_assets.json" "$ref/render/source_assets.json" <<'PY'
import json,sys
a,b = [json.load(open(p)) for p in sys.argv[1:]]
if a != b: raise ValueError("Kitchen source assets differ from verified native replay")
PY
else
    "$blender" -b "$blend" -t 12 --python-exit-code 1 -P _scripts/render_studio_bake_gt.py -- \
        --cameras "$ref/transforms.json" --output "$render"
fi
cp -n "$prior/replay-check.json" "$ref/replay-check.json"
"$blender" -b -t 4 --python-exit-code 1 -P _scripts/package_bake_holdout.py -- package --root "$ref" --render "$render"
if [[ ! -e "$ref/Image" ]]; then ln -s "$render/Image" "$ref/Image"; fi
