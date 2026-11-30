"""Recompute both historical eight-camera HDR comparisons directly from their original EXRs."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from _scripts.diagnose_kitchen_relighting import Inputs, manifest, regions, render
from _scripts.kitchen_render_comparison import save, sha256
from _scripts.score_window_edit import load_gt, matched_cameras


def measure(pred, ref, masks):
    error = np.abs(pred-ref).mean(axis=-1)
    return {k: dict(pixels=int(m.sum()), l1_sum=float(error[m].sum(dtype=np.float64))) for k,m in masks.items()}


def aggregate(rows):
    result = {}
    for mode in ("noisy","denoised"):
        groups = {}
        denominator = sum(r["ar"][mode]["full"]["pixels"] for r in rows.values())
        for zone in ("full","emitter","metal","other","bright_glossy"):
            count = sum(r["ar"][mode][zone]["pixels"] for r in rows.values())
            sums = {k:sum(r[k][mode][zone]["l1_sum"] for r in rows.values()) for k in ("ar","arm")}
            groups[zone] = {"pixels":count, **{k:v/count if count else None for k,v in sums.items()},
                            "weighted_delta": (sums["arm"]-sums["ar"])/denominator}
        np.testing.assert_allclose(groups["full"]["weighted_delta"],
                                   sum(groups[k]["weighted_delta"] for k in ("emitter","metal","other")),atol=1e-12)
        result[mode] = groups
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    base = Path("_output/kitchen-metallic-v1-400")
    data = Path("_output/kitchen-metallic-v1-dataset")
    paired = Path("_output/kitchen-four-phase-v1/test50")
    states = {}
    for state in (0,100):
        receipt = base / f"s{state}-material-diagnostic.json"
        old = json.loads(receipt.read_text())
        inp = Inputs()
        left, right = paired/"original",paired/("relit" if state else "original")
        ids = list(old["per_view"])
        cameras = matched_cameras(manifest(inp,data),manifest(inp,left),manifest(inp,right),",".join(ids))
        rows = {}
        for index,(name,name_a,name_b) in cameras.items():
            a,b = load_gt(inp,left,name_a),load_gt(inp,right,name_b)
            depth,rough,metal = [inp.exr(data/f/(name+".exr"),"scalar") for f in ("Depth","Roughness","Metallic")]
            m = regions(a,b,{"depth":depth},rough,metal,1e-6)
            masks = dict(full=m["full"], emitter=m["relit_emitter"],metal=m["metal"],
                         other=~(m["relit_emitter"]|m["metal"]), bright_glossy=m["bright_glossy_proxy"])
            row = {}
            for model, key in (("ar","baseline"),("arm","candidate")):
                candidates = [Path(p) for p in old["input_sha256"]
                    if Path(p).name.startswith(name+"_spp64_radiance_noisy")
                    and ("kitchen-metallic-v1-candidate-" in p) == (model=="arm")]
                if len(candidates) != 1:
                    raise ValueError(f"Ambiguous archived render for {index} {model}")
                rendered = render(inp,candidates[0].parent,name,64)
                row[model] = {mode:measure(rendered[mode],b["rgb"],masks) for mode in ("noisy","denoised")}
                row[model]["closure_max"] = float(np.abs(rendered["noisy"]-rendered["emission"]
                                                           -rendered["direct"]-rendered["indirect"]).max())
                for mode in ("noisy","denoised"):
                    for new,old_zone in (("full","full"),("metal","metal"),("emitter","relit_emitter"),
                                         ("bright_glossy","bright_glossy_proxy")):
                        r = row[model][mode][new]
                        expected = old["per_view"][str(index)][key][mode]["region"][old_zone]
                        assert r["pixels"] == expected["pixels"]
                        if r["pixels"]:
                            np.testing.assert_allclose(r["l1_sum"]/r["pixels"],expected["mae"],rtol=0,atol=1e-8)
            rows[str(index)] = row
        for path,digest in inp.hashes.items():
            if digest != old["input_sha256"][path]:
                raise ValueError(f"Changed archived input: {path}")
        states[str(state)] = dict(old_receipt_sha256=sha256(receipt),summary=aggregate(rows),
                                  per_frame=rows, verified_input_files=len(inp.hashes))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    save(args.output,states)


if __name__ == "__main__":
    main()
