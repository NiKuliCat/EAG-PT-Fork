"""Score matched linear EXRs and material masks for the three locked lighting conditions."""
import argparse
from pathlib import Path
import numpy as np

from _scripts.diagnose_kitchen_relighting import Inputs, RGB
from _scripts.kitchen_render_comparison import save, sha256
from _scripts.metal_studio_eval import locked
from _scripts.metal_studio_fit import PROTOCOL, read
from _scripts.score_window_edit import perceptual_scores, psnr, srgb


def rendered(folder, frame, spp, mode):
    pattern = f"{frame}_spp{spp}_radiance_{'noisy*' if mode == 'noisy' else '*denoised*'}.exr"
    hits = sorted(folder.glob(pattern))
    if len(hits) != 1:
        raise ValueError(f"Expected one matching EXR for {folder / pattern}; got {len(hits)}")
    return hits[0]


def metrics(pred, gt, metal, include_perceptual):
    residual = np.abs(pred - gt).mean(axis=-1)
    mse = (srgb(pred) - srgb(gt))**2
    result = {"mae": float(residual.mean(dtype=np.float64)), "metal_pixels": int(metal.sum()),
              "metal_error_sum": float(residual[metal].sum(dtype=np.float64)),
              "psnr": psnr(mse, np.ones_like(metal, dtype=bool))}
    if include_perceptual:
        result.update(perceptual_scores(pred,gt))
    return result


def score_model(dataset, run, output, info, variant, spp):
    names = info["test"] if spp == 64 else info["representatives"]
    lights = read(PROTOCOL)["render"]["lights"]
    receipts = {}
    for light in lights:
        folder = run/f"spp{spp}"/variant/light
        receipt = read(folder/"receipt.json")
        if set(receipt["frames"]) != set(names) or receipt["spp"] != spp:
            raise ValueError(f"Render set is incomplete: {folder}")
        key = "checkpoint_sha256" if variant == "b0" else "input_sha256"
        if receipt[key] != info["models"][variant][light]:
            raise ValueError(f"Render did not use the locked model: {folder}")
        receipts[light] = sha256(folder/"receipt.json")
    inp = Inputs()
    rows = {}
    for name in names:
        def read_gt(light, channel, channels):
            return inp.exr(dataset/light/channel/(name+".exr"), channels)
        valid = read_gt("L0","Valid","scalar") > .5
        depth = read_gt("L0","Depth","scalar")
        metal = (valid & (depth>0) & (depth<1e8) & (read_gt("L0","Emit","emitter") <= 1e-6) &
                 (read_gt("L0","Metallic","scalar") > .5))
        original, rows[name] = {}, {}
        for light in lights:
            folder = run/f"spp{spp}"/variant/light
            gt = read_gt(light,"Image",RGB)
            rows[name][light] = {}
            for mode in ("noisy","denoised"):
                pred = inp.exr(rendered(folder,name,spp,mode),RGB)
                data = metrics(pred,gt,metal,mode=="denoised")
                if light == "L0":
                    original[mode] = pred - gt
                else:
                    data["light_delta_mae"] = float(np.abs((pred - gt) - original[mode]).mean(dtype=np.float64))
                rows[name][light][mode] = data
    save(output / f"{variant}.json", {"frames":rows, "receipts":receipts, "hashes":inp.hashes})


def aggregate(rows, ids, light, mode):
    sample = [rows[name][light][mode] for name in ids]
    result = {key:float(np.mean([a[key] for a in sample])) for key in sample[0]
              if key not in ("metal_error_sum","metal_pixels")}
    count = sum(a["metal_pixels"] for a in sample)
    result["metal_mae"] = sum(a["metal_error_sum"] for a in sample)/count if count else None
    result["metal_pixels"] = count
    return result


def paired(a, b, ids, light):
    x = [a[n][light]["denoised"] for n in ids]
    y = [b[n][light]["denoised"] for n in ids]
    if [r["metal_pixels"] for r in x] != [r["metal_pixels"] for r in y]:
        raise ValueError("Different metal supports in a paired comparison")
    seed = read(PROTOCOL)["uncertainty"]["seed"]
    rng = np.random.default_rng(seed)
    indices = rng.integers(0,len(ids),size=(2000,len(ids)))
    out = {}
    for key in ("mae","psnr","lpips","hdr_flip","metal_mae","light_delta_mae"):
        if key == "light_delta_mae" and light=="L0":
            continue
        if key == "metal_mae":
            d = np.array([v["metal_error_sum"]-w["metal_error_sum"] for v,w in zip(x,y)])
            count = np.array([v["metal_pixels"] for v in x])
            if not count.sum():
                out[key] = None
                continue
            weights = count[indices].sum(axis=1)
            samples = d[indices].sum(axis=1)[weights>0]/weights[weights>0]
            point = d.sum()/count.sum()
            each = {n:float(z/c) for n,z,c in zip(ids,d,count) if c}
        else:
            d = np.array([v[key]-w[key] for v,w in zip(x,y)])
            samples = d[indices].mean(axis=1)
            point = d.mean()
            each = dict(zip(ids,d.tolist()))
        out[key] = {"delta":float(point),"ci95":np.quantile(samples,[.025,.975]).tolist(),
                    "per_frame":each,"worst":sorted(each,key=each.get,reverse=(key!="psnr"))[:5]}
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset","run","output"):
        p.add_argument("--"+name,required=True,type=Path)
    p.add_argument("--spp",type=int,choices=(64,1024),required=True)
    args = p.parse_args()
    info = locked(args.dataset,args.run)
    args.output.mkdir(parents=True,exist_ok=True)
    names = info["test"] if args.spp==64 else info["representatives"]
    lights = read(PROTOCOL)["render"]["lights"]
    datasets, results = {}, {}
    for variant in info["models"]:
        path = args.output / (variant + ".json")
        if not path.exists():
            score_model(args.dataset,args.run,args.output,info,variant,args.spp)
        record = read(path)
        for light in lights:
            if record["receipts"][light] != sha256(args.run/f"spp{args.spp}"/variant/light/"receipt.json"):
                raise ValueError(f"Scored inputs have changed for {variant} {light}")
        rows = record["frames"]
        datasets[variant] = rows
        results[variant] = {l:{m:aggregate(rows,names,l,m) for m in ("noisy","denoised")} for l in lights}
    comparisons = {}
    for cand, base in (("arm","lambert"),("arm","arm_lambert"),("arm","ar"),("ar","constant"),("arm","b0"),
                       ("ar","lambert"),("ar","b0"),("rgb_arm","rgb_lambert"),("rgb_arm","b0")):
        if cand not in datasets:
            continue
        comparisons[cand+"-"+base] = {l:paired(datasets[cand],datasets[base],names,l) for l in lights}
    summary = {"spp":args.spp,"frames":names,"models":results,"paired":comparisons,
               "lock_sha256":sha256(args.run/"frozen/lock.json")}
    if args.spp==64 and info["metal_promoted"]:
        material_gate = read(args.run/"test-material/results.json")["adoption"]
        deltas = {l:comparisons["arm-ar"][l]["psnr"]["delta"] for l in lights}
        checks = {l:d>=-.2 for l,d in deltas.items()}
        adoption = material_gate["passed"] and all(checks.values())
        gain = comparisons["arm-lambert"]["L2"]
        mechanism = gain["mae"]["delta"]<0 and gain["metal_mae"] is not None and gain["metal_mae"]["delta"]<0
        summary["decision"] = {"material":material_gate, "psnr_deltas":deltas,"per_light_pass":checks,
                               "adopted":adoption,"l2_improved_vs_matched_lambert":mechanism,
                               "supported_mechanism":adoption and mechanism}
    elif args.spp==64:
        summary["decision"] = {"adopted":False,"supported_mechanism":False,"reason":"Failed 30-step training screen"}
    if args.spp==64:
        comparison = comparisons["rgb_arm-rgb_lambert"]["L2"]
        summary["decision"]["rgb_only_l2_improvement"] = (comparison["mae"]["delta"] < 0 and
            comparison["metal_mae"] is not None and comparison["metal_mae"]["delta"] < 0)
    save(args.output/"summary.json", summary)


if __name__ == "__main__":
    main()
