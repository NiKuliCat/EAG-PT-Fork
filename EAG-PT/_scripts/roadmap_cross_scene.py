"""Summarize paired five-scene results and publish the fixed-light baking handoff."""

import argparse
import json
from pathlib import Path
import numpy as np

from _scripts.kitchen_render_comparison import save, sha256


SCENES = ("kitchen","livingroom","classroom","conference","lectureroom")
SYNTHETIC = ("kitchen","livingroom")


def aggregate(root):
    evidence, rows, gains, intervals = {}, [], {}, {}
    for scene in SCENES:
        case = root/f"benchmark-{scene}"
        score = case/("scores" if scene in SYNTHETIC else "A/scores")
        result_path, per_view_path = score/"results.json", score/"per-view.json"
        summary = json.loads(result_path.read_text())
        views = json.loads(per_view_path.read_text())
        evidence[scene] = {"result":str(result_path),"sha256":sha256(result_path),"per_view_sha256":sha256(per_view_path)}
        lights = ("A","B") if scene in SYNTHETIC else ("A","B","C") if scene=="lectureroom" else ("A",)
        for spp in (64,1024):
            for light in lights:
                key = lambda arm:f"{spp}/{arm}/{light}/denoised"
                a, b = views[key("rgb_arm")], views[key("rgb_lambert")]
                if not a or set(a)!=set(b) or set(a)!=set(views[key("b0")]):
                    raise ValueError(f"Unpaired camera identities in {scene}/{light}/{spp}")
                names = sorted(a)
                delta = np.array([a[n]["linear_mae"]-b[n]["linear_mae"] for n in names])
                indices = np.random.default_rng(0).integers(len(names),size=(2000,len(names)))
                ci = np.quantile(delta[indices].mean(1),[.025,.975]).tolist()
                means = {arm:summary["metrics"][key(arm)] for arm in ("b0","rgb_lambert","rgb_arm")}
                item = {"scene":scene,"spp":spp,"light":light,"n":len(names),"means":means,
                        "pbr_minus_lambert_mae":float(delta.mean()),"ci95":ci,"worst_camera":names[delta.argmax()]}
                rows.append(item)
                if spp==64 and light==("C" if scene=="lectureroom" else "B"):
                    gains[scene] = item["pbr_minus_lambert_mae"]
                    intervals[scene] = ci
    dual_path = root/"benchmark-lectureroom/AB/scores/results.json"
    dual = json.loads(dual_path.read_text())
    metric = "64/C/denoised/linear_mae"
    dual_key = "64/rgb_arm/C/denoised"
    original = next(r for r in rows if (r["scene"],r["spp"],r["light"])==("lectureroom",64,"C"))
    return {"five_scene_results":evidence,"rows":rows,
            "primary_relight_rgb_only_deltas":gains,"primary_relight_ci95":intervals,
            "scene_mean_relight_mae_delta":float(np.mean(list(gains.values()))),
            "scenes_with_lower_matched_mae":sum(v<0 for v in gains.values()),
            "two_geometry_direction_gate":sum(v<0 for v in gains.values())>=2,
            "lectureroom_dual": {"result":str(dual_path),"sha256":sha256(dual_path),
                 "C_dual_minus_single_mae":dual["metrics"][dual_key]["linear_mae"]-original["means"]["rgb_arm"]["linear_mae"],
                 "C_dual_pbr_vs_dual_lambert":dual["pbr_minus_lambert"][metric]},
            "material_ground_truth":{"classroom":False,"conference":False,"lectureroom":False},
            "paired_relight_available":list(gains)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",required=True,type=Path)
    parser.add_argument("--out",required=True,type=Path)
    args=parser.parse_args()
    report=aggregate(args.root.resolve())
    args.out.mkdir(exist_ok=False,parents=True)
    save(args.out/"five-scene.json",report)
    header=["# 五场景原光与改灯配对实验","","所有主列均使用原始输入。Lambert 与 PBR 使用配对的 RGB 训练预算。",
            "原光记为 A。Kitchen 和 Livingroom 的独立改灯为 B，LectureRoom 的第三灯为 C。","",
            "|场景|灯况|SPP|相机|官方 B0 MAE|同预算 Lambert MAE|同预算 PBR MAE|PBR−Lambert 的 95% 相机区间|",
            "|---|---|---:|---:|---:|---:|---:|---|"]
    for r in report["rows"]:
        m=r["means"]
        header.append(f"|{r['scene']}|{r['light']}|{r['spp']}|{r['n']}|{m['b0']['linear_mae']:.5f}|"
                      f"{m['rgb_lambert']['linear_mae']:.5f}|{m['rgb_arm']['linear_mae']:.5f}|"
                      f"[{r['ci95'][0]:.5f}, {r['ci95'][1]:.5f}]|")
    header.extend(["",f"三个具备配准改灯参考的场景中，{report['scenes_with_lower_matched_mae']} 个场景的同预算 PBR 在独立灯况降低了线性 MAE。",
                   f"按场景等权的差值为 {report['scene_mean_relight_mae_delta']:+.5f}。",
                   f"LectureRoom 双灯训练相对单灯训练在 C 灯的 MAE 差值为 {report['lectureroom_dual']['C_dual_minus_single_mae']:+.5f}。",
                   "FR 两景只有原光参考。原生材质误差及 AOV 辅助对照见对应场景结果。",""])
    (args.out/"five-scene.md").write_text("\n".join(header),encoding="utf-8")
