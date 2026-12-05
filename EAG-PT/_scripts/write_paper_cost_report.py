"""Recompute the matched points from portable raw receipts and write a readable results table."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics

import numpy as np


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",required=True,type=Path)
    args=p.parse_args()
    root=args.root
    out=root/"report"
    res=read(out/"results.json")
    raw=read(out/"timed-per-view.json")
    existing=read(out/"existing-per-view.json")
    metal=read(out/"metal-pairs.json")
    if sha(root/"protocol.json")!=res["protocol"]: raise ValueError("Protocol checksum mismatch")
    arms=("b0","rgb_lambert","rgb_arm","rgb_arm_rr")
    lines=["# 原有数据集改灯实验：材质响应与渲染耗时","",
           "原有模型、场景和照明全部复用。速度候选使用与当前 RGB PBR 完全相同的 PLY，仅打开第 3 次反弹后的俄罗斯轮盘终止。所有新计时使用一张 RTX 4090。","",
           "## 全量历史视角，64 SPP","",
           "线性 HDR MAE 越低越好。改灯响应误差对比渲染与真值的“改灯减原光”差值。三列依次为官方 B0、同预算 RGB Lambert 和 RGB PBR。","",
           "|场景与照明|相机数|全图 MAE，B0 / Lambert / PBR|响应 MAE，B0 / Lambert / PBR|PBR 优于 Lambert 的相机|",
           "|---|---:|---|---|---:|"]
    for s,h in existing.items():
        light=h["light"]
        views=[h["views"][f"64/{a}/{light}/denoised"] for a in arms[:3]]
        vals=[h["means"][f"64/{a}/{light}/denoised"] for a in arms[:3]]
        for v,m in zip(views,vals):
            if abs(np.mean([r["linear_mae"] for r in v.values()])-m["linear_mae"])>1e-10: raise ValueError(s)
        mae=" / ".join(f"{r['linear_mae']:.5f}" for r in vals)
        delta=" / ".join(f"{r['light_delta_mae']:.5f}" for r in vals) if light!="A" else "缺配准改灯真值"
        wins=sum(views[2][n]["linear_mae"]<views[1][n]["linear_mae"] for n in views[1])
        lines.append(f"|{s} {light}|{len(views[0])}|{mae}|{delta}|{wins}/{len(views[0])}|")
    lines+=["","## Kitchen 真金属区域，改灯 B、50 个历史视角","",
            "原生 Metallic > 0.5、原光与改灯深度均有效且差不超过 0.02，去掉改灯后发光体。高光取每相机真金属区域的 GT 亮度最高 10%。区域 MAE 按有效像素汇总。","",
            "|模型|金属 MAE|高光 MAE|高光平均亮度偏差|金属光照变化量 MAE|","|---|---:|---:|---:|---:|"]
    for a in (*arms[:3],"aov_lambert","aov_pbr"):
        d=existing["kitchen"]["means"][f"64/{a}/B/denoised"]["regions"]
        lines.append(f"|{a}|{d['metal']['mae']:.5f}|{d['metal_highlight']['mae']:.5f}|{d['metal_highlight']['luma_bias']:+.5f}|{d['light_delta_metal']['mae']:.5f}|")
    lines+=["","相机配对重采样 5,000 次，每次按入样相机的区域像素总数重新加权。差值为前者减后者。","",
            "|对照|金属 MAE 差|95% 区间|像素 / 有效视角|","|---|---:|---|---:|"]
    for key in ("rgb_arm/rgb_lambert/metal","rgb_arm/b0/metal","aov_pbr/aov_lambert/metal"):
        d=metal[key];lo,hi=d["ci95"]
        lines.append(f"|{key.rsplit('/',1)[0]}|{d['delta']:+.5f}|[{lo:+.5f}, {hi:+.5f}]|{d['support']} / {d['views']}|")
    lines+=["","## 已有独立合成场景 Metal Studio，改灯 L2","",
            "该场景单列，前三臂使用原可得输入，后两臂使用材质真值辅助。","",
            "|模型|全图 MAE|真金属 MAE|PSNR (dB)|","|---|---:|---:|---:|"]
    studio=read(root/"historical/metal-studio-fit-v1/score64/summary.json")
    for a in ("b0","rgb_lambert","rgb_arm","lambert","arm"):
        d=studio["models"][a]["L2"]["denoised"]
        lines.append(f"|{a}|{d['mae']:.5f}|{d['metal_mae']:.5f}|{d['psnr']:.2f}|")
    lines+=["","## 同相机质量–耗时曲线","",
            "每景固定 4 个等间隔历史相机、两次实测、三档 SPP。表中秒数先取每相机两次运行的中位数，再对相机取均值。同步边界包括光线生成、分配、7 次反弹路径追踪和同口径去噪，模型/BVH 常驻，读取、保存与评分另计。每格依次为实测秒/帧和线性 HDR MAE。","",
            "|场景|模型|4 SPP|16 SPP|64 SPP|","|---|---|---|---|---|"]
    for s,table in res["curves"].items():
        for a in arms:
            timing=read(root/s/a/"timing.json")
            if len(timing["rows"])!=24: raise ValueError("Lost timing rows")
            cells=[]
            for spp in (4,16,64):
                k=f"{a}/{spp}"
                observed=raw[s][k];names=timing["names"]
                if set(names)!=set(observed): raise ValueError(k)
                times=[]
                for n in names:
                    tt=[r["seconds"] for r in timing["rows"] if r["spp"]==spp and r["name"]==n]
                    if len(tt)!=2 or tt!=observed[n]["raw_seconds"]:raise ValueError((s,k,n))
                    times.append(statistics.median(tt))
                t=float(np.mean(times));m=float(np.mean([observed[n]["linear_mae"] for n in names]))
                if max(abs(t-table[k]["seconds"]),abs(m-table[k]["linear_mae"]))>1e-9:raise ValueError(k)
                cells.append(f"{t:.3f} s / {m:.5f}")
            lines.append("|"+"|".join([s,a,*cells])+"|")
    lines+=["","![逐场景实测曲线](quality-time.png)","","## 实测档位中的等质量速度比","",
            "目标为相应对照在同四视角的 64 SPP 全图平均 MAE。每个方法取不超过目标误差的最快实测档位。速度比为对照 64 SPP 耗时除以该档位耗时；空栏表示所有实测档位均未达到。金属局部与全图目标另报。","",
            "|场景|64 SPP 参照|目标 MAE|B0|RGB Lambert|RGB PBR|RGB PBR + RR|","|---|---|---:|---|---|---|---|"]
    for s,targets in res["targets"].items():
        table=res["curves"][s]
        for ref,d in targets.items():
            cells=[]
            for a in arms:
                options=[(table[f"{a}/{i}"]["seconds"],i) for i in (4,16,64) if table[f"{a}/{i}"]["linear_mae"]<=d["target"]]
                v=d["choices"][a]
                if not options:
                    if v is not None: raise ValueError("Spurious speedup")
                    cells.append("—"); continue
                t,i=min(options);factor=table[f"{ref}/64"]["seconds"]/t
                if abs(v["speedup"]-factor)>1e-9:raise ValueError("Speed ratio mismatch")
                cells.append(f"{i} SPP · {factor:.2f}×")
            lines.append("|"+"|".join([s,ref,f"{d['target']:.5f}",*cells])+"|")
    lines+=["","## 复核数据","","[各档评分、配对区间和目标](results.json) · [计时相机逐帧分数](timed-per-view.json) · [五景逐相机历史分数，含 1024 SPP 代表角](existing-per-view.json) · [原生金属掩码计数与误差](kitchen-regions.json) · [源 EXR 指纹](input-sha256.json)","",
            "[Kitchen 金属区域裁剪](kitchen-metal.webp) · [Kitchen 全景](kitchen.webp) · [Livingroom](livingroom.webp) · [真实 LectureRoom](lectureroom.webp)"]
    (out/"实验结果.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


if __name__=="__main__":main()
