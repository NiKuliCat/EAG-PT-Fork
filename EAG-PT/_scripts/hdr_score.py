"""Compare raw linear A8 and Cycles radiance, with exact additive MAE attribution."""
import argparse
import hashlib
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from _scripts.diagnose_kitchen_relighting import Inputs, render, LUMA, hit, RGB
from _scripts.kitchen_render_comparison import save, sha256
from _scripts.score_window_edit import psnr, srgb

FIELDS = ("emission","direct","indirect")


def shapley(ar, arm, ref, masks):
    """Marginal changes in raw MAE, averaging all six orders of replacing component images."""
    def cost(components):
        pred = sum(((arm if f in components else ar)[f].astype(np.float64)) for f in FIELDS)
        error = np.abs(pred-ref).mean(axis=-1)
        return {z: float(error[m].mean()) for z,m in masks.items() if m.any()}
    costs = {frozenset(subset):cost(subset) for n in range(4) for subset in itertools.combinations(FIELDS,n)}
    contributions = {}
    for z in costs[frozenset()]:
        phi = {}
        for f in FIELDS:
            value = 0.
            for subset,result in costs.items():
                if f not in subset:
                    k = len(subset)
                    weight = math.factorial(k)*math.factorial(2-k)/6.
                    value += weight*(costs[subset|{f}][z]-result[z])
            phi[f] = value
        full_delta = costs[frozenset(FIELDS)][z] - costs[frozenset()][z]
        np.testing.assert_allclose(sum(phi.values()),full_delta,rtol=0,atol=1e-10)
        contributions[z] = phi
    return contributions


def regional_errors(pred, ref, masks):
    delta = pred.astype(np.float64) - ref
    return {z:{"mae":float(np.abs(delta[m]).mean()),"signed_rgb":delta[m].mean(axis=0).tolist(),
               "signed_luma":float(delta[m].mean(axis=0) @ LUMA)}
            for z,m in masks.items() if m.any()}


def score_pair(raw, reference, mask):
    target = reference["combined"]
    scored = {}
    for model,x in raw.items():
        scored[model] = {mode:regional_errors(x[mode],target,mask) for mode in ("noisy","denoised")}
        scored[model]["component_errors"] = {k:regional_errors(x[k],reference[k],mask) for k in FIELDS}
        scored[model]["denoised_psnr"] = psnr((srgb(x["denoised"])-srgb(target))**2,mask["full"])
        scored[model]["closure_max"] = float(np.abs(x["noisy"]-x["direct"]-x["indirect"]-x["emission"]).max())
    scored["raw_delta_attribution"] = shapley(raw["ar"],raw["arm"],target,mask)
    scored["reference"] = {k: {z: float(reference[k][m].mean(axis=0,dtype=np.float64)@LUMA)
                              for z,m in mask.items() if m.any()} for k in reference}
    scored["pixels"] = {z:int(m.sum()) for z,m in mask.items()}
    return scored


def summary(rows):
    out = {}
    for state in (0,100):
        for spp,seed in ((64,0),(1024,0),(1024,19)):
            for bounce in (7,17):
                selected = [v for v in rows if (v["state"],v["spp"],v["seed"],v["reference_bounces"])
                            ==(state,spp,seed,bounce)]
                if not selected:
                    continue
                s = {}
                for mode in ("noisy","denoised"):
                    s[mode] = {model:float(np.mean([r[model][mode]["full"]["mae"] for r in selected]))
                               for model in ("ar","arm")}
                    s[mode]["delta"] = s[mode]["arm"]-s[mode]["ar"]
                s["denoised_psnr"] = {model:float(np.mean([r[model]["denoised_psnr"] for r in selected])) for model in ("ar","arm")}
                s["shapley_full_noisy"] = {f:float(np.mean([r["raw_delta_attribution"]["full"][f] for r in selected])) for f in FIELDS}
                s["frames"] = [r["frame"] for r in selected]
                out[f"s{state}-n{spp}-seed{seed}-b{bounce}"] = s
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol",type=Path)
    parser.add_argument("dataset",type=Path)
    parser.add_argument("renders",type=Path)
    parser.add_argument("cycles",type=Path)
    parser.add_argument("archive",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    p = json.loads(args.protocol.read_text())
    lf = args.protocol.read_bytes().replace(b"\r\n", b"\n")
    protocol_hashes = {hashlib.sha256(b).hexdigest() for b in (lf, lf.replace(b"\n",b"\r\n"))}
    archive = json.loads(args.archive.read_text())
    if sha256(args.dataset/"transforms.json") != p["manifest_sha256"]:
        raise ValueError("Camera mismatch")
    rows = []
    inp = Inputs()
    for spp,seed,frames in [(64,0,list(p["frames"].values())),(1024,0,p["high_spp_frames"]),
                            (1024,19,p["high_spp_frames"])]:
        for state in (0,100):
            for frame in frames:
                name = p["frame_names"][str(frame)]
                raw = {}
                for model in ("ar","arm"):
                    dest = args.renders/f"{model}-s{state}-n{spp}-seed{seed}"
                    done = json.loads((dest/"hdr-render.json").read_text())
                    if done["protocol_sha256"] not in protocol_hashes or frame not in done["frames"]:
                        raise ValueError(f"Render manifest mismatch at {dest}")
                    raw[model] = render(inp,dest,name,spp)
                    if any(inp.hashes[k] != v for k,v in done["exr_sha256"].items() if k in inp.hashes):
                        raise ValueError(f"EXR changed at {dest}")
                orig_emit = inp.exr(args.dataset/"Emit"/(name+".exr"),"emitter")>1e-6
                depth,metal,rough = [inp.exr(args.dataset/f/(name+".exr"),"scalar") for f in ("Depth","Metallic","Roughness")]
                for bounce in ([7,17] if frame in p["high_spp_frames"] else [7]):
                    stem = args.cycles/f"f{frame}-s{state}-b{bounce}"
                    meta = json.loads(stem.with_suffix(".json").read_text())
                    if meta["protocol_sha256"] not in protocol_hashes or meta["compact_sha256"] != sha256(stem.with_suffix(".npz")):
                        raise ValueError(f"Reference mismatch {stem}")
                    with np.load(stem.with_suffix(".npz")) as compressed:
                        ref = {k:compressed[k] for k in compressed.files}
                        src = ref["emission"].max(axis=-1)>1e-6
                        eligible = hit(depth)&~orig_emit&~src
                        masks = dict(full=np.ones_like(src),emitter=src,
                                     metal=eligible&(metal>.5),diffuse=eligible&(metal<=.05)&(rough>=.5))
                        masks["other"] = ~(src|masks["metal"])
                        y = ref["combined"]@LUMA
                        glossy = eligible&(rough<.25)
                        masks["bright_glossy"] = glossy&(y>=np.quantile(y[glossy],.9)) if glossy.any() else glossy
                        scored = score_pair(raw,ref,masks)
                    rows.append(dict(frame=frame,state=state,spp=spp,seed=seed,reference_bounces=bounce,
                                     cycles_closure_mae=meta["closure_mae"],**scored))
    summaries = summary(rows)
    # Additional reference-seed sensitivity check when the independent Cycles run is available.
    repeat_folder=args.cycles.parent/"cycles-seed19"
    repeats=[]
    if repeat_folder.is_dir():
        for frame in p["high_spp_frames"]:
            name=p["frame_names"][str(frame)]
            files=[f/f"f{frame}-s0-b7.npz" for f in (args.cycles,repeat_folder)]
            refs=[]
            for file,seed in zip(files,(0,19)):
                meta=json.loads(file.with_suffix(".json").read_text())
                if (meta["compact_sha256"]!=sha256(file) or meta["seed"]!=seed or
                        meta["protocol_sha256"] not in protocol_hashes or meta["camera_sha256"]!=p["manifest_sha256"]):
                    raise ValueError(f"Independent Cycles seed mismatch: {file}")
                with np.load(file) as z:
                    refs.append(z["combined"])
            for seed in (0,19):
                pred=[render(inp,args.renders/f"{m}-s0-n1024-seed{seed}",name,1024)["denoised"] for m in ("ar","arm")]
                deltas=[float(np.abs(pred[1]-r).mean(dtype=np.float64)-np.abs(pred[0]-r).mean(dtype=np.float64)) for r in refs]
                repeats.append(dict(frame=frame,a8_seed=seed,cycles_seeds=[0,19],arm_minus_ar=deltas,
                                    reference_mae=float(np.abs(refs[0]-refs[1]).mean(dtype=np.float64))))
    high = [summaries[f"s0-n1024-seed{s}-b7"]["denoised"] for s in (0,19)]
    noise = max(abs(high[0][m]-high[1][m]) for m in ("ar","arm","delta"))
    ref_shift = max(abs(high[i]["delta"]-summaries[f"s0-n1024-seed{s}-b17"]["denoised"]["delta"])
                    for i,s in enumerate((0,19)))
    positive = summaries["s0-n64-seed0-b7"]["denoised"]["delta"]
    high_mean = float(np.mean([x["delta"] for x in high]))
    supported = positive>0 and min(v["delta"] for v in high)>max(noise,ref_shift)
    save(args.output,dict(protocol_sha256=sha256(args.protocol), archived_sha256=sha256(args.archive),
        archived={s:a["summary"] for s,a in archive.items()}, summary=summaries, frames=rows,
        supplemental_cycles_repeat=repeats,
        diagnosis=dict(dev4_original_denoised_delta=positive, high2_original_denoised_delta=high_mean,
            same_estimator_seed_span=noise, reference_bounce_delta_span=ref_shift,
            single_factor_followup_required=bool(supported)),
        definition="All MAEs are linear RGB per-channel means. A8 direct is a single surface-to-emitter segment; later segments are indirect. Cycles Diff/Gloss/Trans Dir and Ind include their color factors. Emit+Env is matched to A8 emission. Development masks use original GT material AOVs excluding emitter pixels in either light state for surface classes. Raw changes use exact 3-factor Shapley attribution; noisy and denoised errors are reported separately. Seed span is an empirical two-seed range."))


if __name__ == "__main__":
    main()
