#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
root="${1:?relative output folder under _output}"
native="${2:?registered Livingroom native Principled AOV directory}"
stage0="${3:-_output/fourphase-livingroom-stage0/iter30000-plys/optimized-2d-gaussians.ply}"
data=_data/Blender/livingroom
frames=0,40,48,88,120,240,320,376
mkdir "_output/$root"
git rev-parse HEAD > "_output/$root/git-commit.txt"
sha256sum "$stage0" "$data/points3d.ply" "$data/transforms.json" "$native/manifest.json" \
    _data/Blender/livingroom-relighted/transforms.json \
    _output/Blender-assets-lightball_0-radiant/iter30000-plys/optimized-2d-gaussians.ply > "_output/$root/inputs.sha256"
python -u -m _scripts.livingroom_transfer fit --data "$data" --ply "$stage0" \
    --steps 700 --lr .02 --out "_output/$root/diffcol" 2>&1 | tee "_output/$root/diffcol.log"
python -u -m _scripts.livingroom_transfer fit --data "$data" --ply "_output/$root/diffcol/material.ply" \
    --native "$native" --native-set all --steps 700 --lr .012 --out "_output/$root/principled" \
    2>&1 | tee "_output/$root/principled.log"
for scenario in 0 110; do
    bash _scripts/pbr-p4-validation.sh "$data" "_output/$root/principled/material.ply" \
        64 7 "$scenario" "$root-s$scenario" true true false .01 "$frames" '1,0,2.25' true
done
python -u -m _scripts.livingroom_transfer score --data "$data" \
    --s0 "_output/$root-s0/2-pathtracing-spp64" --s110 "_output/$root-s110/2-pathtracing-spp64" \
    --out "_output/$root/light-scores.json"
echo LIVINGROOM_TRANSFER_DONE
