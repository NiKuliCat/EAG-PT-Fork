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


def plot_material_effects(out):
    """Draw camera-paired contrasts from the published 64-SPP scores."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    existing = read(out/"existing-per-view.json")
    regions = read(out/"metal-pairs.json")
    fig, (scene_ax, material_ax) = plt.subplots(1,2,figsize=(11.6,4.25))
    fig.subplots_adjust(left=.10,right=.98,bottom=.24,top=.82,wspace=.45)
    colors = ("#006986","#9B422B")
    def point(ax, x, ci, y, group, label):
        ax.errorbar(x,y,xerr=([x-ci[0]],[ci[1]-x]),fmt=("o","s")[group],
                    capsize=3,markersize=6,color=colors[group],lw=1.8,label=label)
    for i,scene in enumerate(("kitchen","livingroom","lectureroom")):
        hist=existing[scene]
        scores=hist["views"]
        def values(arm):
            views=scores[f"64/{arm}/{hist['light']}/denoised"]
            return np.array([views[n]["linear_mae"] for n in sorted(views)])
        for j,(control,label) in enumerate((("rgb_lambert","vs. matched Lambert"),("b0","vs. official EAG-PT"))):
            delta=values("rgb_arm")-values(control)
            idx=np.random.default_rng(1205).integers(len(delta),size=(5000,len(delta)))
            ci=np.percentile(delta[idx].mean(1),[2.5,97.5])
            point(scene_ax,delta.mean(),ci,i+(j-.5)*.24,j,label if i==0 else None)
    for i,metric in enumerate(("metal","metal_highlight","light_delta_metal")):
        for j,(pair,label) in enumerate((("rgb_arm/rgb_lambert","RGB material fit"),("aov_pbr/aov_lambert","Reference materials, same PLY"))):
            v=regions[pair+"/"+metric]
            point(material_ax,v["delta"],v["ci95"],i+(j-.5)*.24,j,label if i==0 else None)
    for ax,labels,title in ((scene_ax,("Kitchen (50)","Livingroom (50)","LectureRoom (13)"),"Relit image, RGB material fit"),
                            (material_ax,("All metal","Brightest 10%","Light change"),"Kitchen, true metal pixels")):
        ax.set_yticks(range(3),labels)
        ax.set_ylim(2.55,-.55)
        ax.set_title(title,loc="left",fontsize=13,fontweight="semibold",pad=12)
        ax.axvline(0,color=".35",linestyle="--",lw=1)
        ax.grid(axis="x",alpha=.2)
        ax.set_axisbelow(True)
        ax.set_xlabel("Difference in linear HDR MAE (lower is better)")
        ax.spines[["top","right"]].set_visible(False)
        ax.legend(loc="upper center",bbox_to_anchor=(.5,-.24),ncol=1,frameon=False,fontsize=9)
    for suffix in ("png","pdf"):
        fig.savefig(out/("material-response."+suffix),dpi=190,bbox_inches="tight")
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",required=True,type=Path)
    p.add_argument("--plot-only",action="store_true",help="Generate the standalone material-response figure using matplotlib")
    args=p.parse_args()
    root=args.root
    out=root/"report"
    if args.plot_only:
        plot_material_effects(out)
        return
    res=read(out/"results.json")
    raw=read(out/"timed-per-view.json")
    existing=read(out/"existing-per-view.json")
    metal=read(out/"metal-pairs.json")
    if sha(root/"protocol.json")!=res["protocol"]: raise ValueError("Protocol checksum mismatch")
    arms=("b0","rgb_lambert","rgb_arm","rgb_arm_rr")
    lines=["# 原有场景的重光照、金属与渲染耗时","",
           "在三个有配准改灯真值的原有场景中，显式微表面模型相对同预算漫反射模型降低了改灯图像和光照变化量的平均误差，104/113 个相机的全图线性误差下降。官方 EAG-PT 在三个场景的全图平均误差均更低。","",
           "Kitchen 的真金属显示了材质估计的重要性。有材质真值辅助时，固定同一模型切换微表面着色，金属整体和最亮 10% 高光均改善。只用 RGB 分别拟合时，金属整体改善，高光平均误差增大。"
           +("固定 RGB 学出的模型后，16 SPP 下切回漫反射可降低 112/113 个视角的全图误差。" if (root/"shader-only/completed.json").is_file() else ""),"",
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
    lines+=["","Kitchen 与 Livingroom 为合成场景。LectureRoom 有真实改灯后、同相机的 HDR 照片。本表的 LectureRoom 模型只用 A 灯训练。Classroom 和 Conference 为实拍原光重建，三个实拍场景均缺逐像素金属真值。原有留出视角已经分析过，属于历史回归集。","",
            "下表比较只用 RGB 拟合的微表面模型与同预算漫反射模型。两者各自优化 800 步。全图 HDR MAE、LPIPS、HDR-FLIP 越低越好，sRGB PSNR 越高越好。官方 B0 使用原方法自己的优化协议。","",
            "|改灯场景|MAE 相对下降|MAE 配对差 95% 区间|PSNR（dB），Lambert → PBR|LPIPS，Lambert → PBR|HDR-FLIP，Lambert → PBR|",
            "|---|---:|---|---|---|---|"]
    five=read(root/"historical/cross-scene/five-scene.json")
    for scene,limits in five["primary_relight_ci95"].items():
        h=existing[scene]
        l,p=[h["means"][f"64/{arm}/{h['light']}/denoised"] for arm in ("rgb_lambert","rgb_arm")]
        vals=[f"{l[k]:.4f} → {p[k]:.4f}" for k in ("psnr","lpips","hdr_flip")]
        lines.append(f"|{scene}|{1-p['linear_mae']/l['linear_mae']:.1%}|[{limits[0]:+.5f}, {limits[1]:+.5f}]|"+"|".join(vals)+"|")
    lines+=["","三个场景的光照变化量与全图误差均改善，Kitchen 的 LPIPS 略有退化。三个场景中，官方 B0 对改灯 GT 的全图平均 MAE 仍最低。LectureRoom 另有 AB 双灯训练的正式评分，它与 A 单灯结果使用不同输入预算。[五景和双灯收据](../historical/cross-scene/five-scene.json)"]
    lines+=["","## Kitchen 真金属区域，改灯 B、50 个历史视角","",
            "原生 Metallic > 0.5、原光与改灯深度均有效且差不超过 0.02，去掉改灯后发光体。高光取每相机真金属区域的 GT 亮度最高 10%。区域 MAE 按有效像素汇总。","",
            "|模型|金属 MAE|高光 MAE|高光平均亮度偏差|金属光照变化量 MAE|","|---|---:|---:|---:|---:|"]
    for a in (*arms[:3],"aov_lambert","aov_pbr"):
        d=existing["kitchen"]["means"][f"64/{a}/B/denoised"]["regions"]
        lines.append(f"|{a}|{d['metal']['mae']:.5f}|{d['metal_highlight']['mae']:.5f}|{d['metal_highlight']['luma_bias']:+.5f}|{d['light_delta_metal']['mae']:.5f}|")
    lines+=["","相机配对重采样 5,000 次，每次按入样相机的区域像素总数重新加权。差值为前者减后者。","",
            "|对照|区域|MAE 差|95% 区间|像素 / 有效视角|","|---|---|---:|---|---:|"]
    for key,d in metal.items():
        pair,region=key.rsplit("/",1)
        lo,hi=d["ci95"]
        lines.append(f"|{pair}|{region}|{d['delta']:+.5f}|[{lo:+.5f}, {hi:+.5f}]|{d['support']} / {d['views']}|")
    lines+=["","Kitchen 的两种 AOV 着色共用同一份已编辑 PLY（SHA-256 以 b9935905 开头），并使用相同材质监督。切换到微表面着色后，金属整体和高光误差均下降。只用 RGB 拟合时，整体金属和金属光照变化量改善，高光均值变差。对官方 B0 的金属光照变化量差值区间包含零。"]
    lines+=["","## 已有独立合成场景 Metal Studio，改灯 L2","",
            "该场景单列，前三臂使用原可得输入，后两臂使用材质真值辅助。","",
            "|模型|全图 MAE|真金属 MAE|PSNR (dB)|","|---|---:|---:|---:|"]
    studio=read(root/"historical/metal-studio-fit-v1/score64/summary.json")
    for a in ("b0","rgb_lambert","rgb_arm","lambert","arm","arm_lambert"):
        d=studio["models"][a]["L2"]["denoised"]
        lines.append(f"|{a}|{d['mae']:.5f}|{d['metal_mae']:.5f}|{d['psnr']:.2f}|")
    lines+=["","最后一行在监督 PBR 的同一份 PLY 上切换回漫反射。50 个留出视角共有 1,142,089 个真金属像素。[Metal Studio 原始评分](../historical/metal-studio-fit-v1/score64/summary.json)"]
    material=read(root/"historical/metal-studio-fit-v1/test-material/results.json")["models"]
    lines+=["","|Metal Studio 材质拟合条件|金属 IoU|金属召回率|粗糙度 MAE|","|---|---:|---:|---:|"]
    for arm,label in (("rgb_arm","仅原光 RGB"),("arm","材质真值辅助")):
        v=material[arm]
        lines.append(f"|{label}|{v['metal']['iou']:.5f}|{v['metal']['recall']:.5f}|{v['materials']['roughness_mae']:.5f}|")
    lines+=["","只用原光 RGB 时，重光照图像虽有改善，仍有大量金属像素未被识别。材质恢复的结论取决于训练时可用的监督。[独立材质真值评分](../historical/metal-studio-fit-v1/test-material/results.json)"]
    history=root/"training-history"
    if history.is_dir():
        lines+=["","## 训练预算与已用时间","",
                "两组共享 Stage 0 起点、几何与同一 800 步训练相机序列。Lambert 每个高斯的三个基色通道参与两阶段优化。PBR 前 400 步更新基色与粗糙度，后 400 步更新金属度，共涉及五个不同的材质标量。表中时间为历史收据里逐步 CUDA 同步计时之和，仅覆盖材质更新。显存为 PyTorch 峰值已分配内存。","",
                "|场景|高斯数|Lambert / PBR 更新秒数|Lambert / PBR 峰值（MiB）|运行提交|","|---|---:|---|---|---|"]
        for scene in existing:
            folder=history/scene
            locks=read(folder/"model-lock.json")
            models=locks.get("models",locks)
            control,new=[read(folder/a/"fit/receipt.json") for a in arms[1:3]]
            if (any(control[k]!=new[k] for k in ("sequence","canonical_source_sha256","source_sha256","gaussians","device","code_commit"))
                    or len(control["sequence"])!=800 or any(models[v["variant"]]!=v["output_sha256"] for v in (control,new))):
                raise ValueError("Training conditions differ for "+scene)
            tt=" / ".join(f"{v['seconds_training']:.2f}" for v in (control,new))
            peak=" / ".join(f"{v['peak_torch_allocated_bytes']/2**20:.1f}" for v in (control,new))
            lines.append(f"|{scene}|{new['gaussians']:,}|{tt}|{peak}|{new['code_commit'][:8]}|")
        lines+=["","上述每种模型每景只有一次历史训练。耗时的方向随场景变化，尚无稳定训练加速证据。端到端训练需另计 Stage 0 和预处理。[成对模型锁及原始训练收据](../training-receipts.tgz)"]
    lines+=["","## 同相机质量–耗时曲线","",
            "每景固定 4 个等间隔历史相机、两次实测、三档 SPP，使用同一张 RTX 4090。速度候选共用 RGB PBR 的 PLY，唯一改动是第 3 次反弹后的俄罗斯轮盘终止。表中秒数先取每相机两次运行的中位数，再对相机取均值。同步边界包括光线生成、分配、最多 7 次反弹的路径追踪和同口径去噪。模型和 BVH 常驻，读取、保存与评分另计。每格依次为实测秒/帧和线性 HDR MAE。","",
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
    confirm=root/"confirmation/report/completed.json"
    if confirm.is_file():
        full=read(confirm);samples=read(confirm.with_name("per-view.json"))
        if full["pilot"]!=sha(out/"results.json") or full["protocol"]!=sha(root/"confirmation/protocol.json"):
            raise ValueError("Confirmation input changed")
        lines+=["","## 16 SPP 全量配对","",
                "确认集为未参加扫描的 101 个相机。下表合并扫描的 12 个，共 113 个。","",
                "|场景|相机|模型|HDR MAE|PSNR|LPIPS|HDR-FLIP|秒/去噪帧|","|---|---:|---|---:|---:|---:|---:|---:|"]
        for scene,cases in full["summary"].items():
            for arm in arms:
                group=samples[scene][arm]
                timing=read(root/"confirmation"/scene/arm/"timing.json")
                fresh={r["name"]:r["seconds"] for r in timing["rows"]}
                prev=raw[scene][arm+"/16"]
                if set(prev)&set(fresh) or set(group)!=set(prev)|set(fresh):raise ValueError("Invalid cohorts")
                if any(group[n]["seconds"]!=t for n,t in fresh.items()) or any(group[n]!=v for n,v in prev.items()):
                    raise ValueError("Unpaired frame")
                m=cases["all"][arm]
                for k in ("linear_mae","psnr","lpips","hdr_flip","seconds"):
                    if abs(m[k]-np.mean([r[k] for r in group.values()]))>1e-8:raise ValueError(k)
                lines.append(f"|{scene}|{len(group)}|{arm}|{m['linear_mae']:.5f}|{m['psnr']:.2f}|{m['lpips']:.5f}|{m['hdr_flip']:.5f}|{m['seconds']:.4f}|")
        lines+=["","下表只含 101 个确认视角。速度比大于 1 表示前者更快；平均 MAE 差小于 0 表示前者误差更小。95% 区间按相机配对重采样。","",
                "|场景|配对|速度比及 95% 区间|MAE 差及 95% 区间|改善视角|","|---|---|---|---|---:|"]
        for scene,cases in full["paired"].items():
            rec=cases["confirmation"]
            for pair,v in rec["pairs"].items():
                lo,hi=v["speedup_ci95"];l,h=v["linear_mae"]["ci95"]
                lines.append(f"|{scene}|{pair}|{v['speedup']:.3f}× [{lo:.3f}, {hi:.3f}]|{v['linear_mae']['mean']:+.6f} [{l:+.6f}, {h:+.6f}]|{v['quality_wins']}/{rec['count']}|")
        lines+=["","[确认集收据与区间](../confirmation/report/completed.json) · [全部 113 个视角的 16 SPP 分数与耗时](../confirmation/report/per-view.json)"]
    attribution=root/"shader-only/completed.json"
    if attribution.is_file():
        d=read(attribution)
        source=read(attribution.with_name("protocol.json"))
        if (d["protocol"]!=sha(attribution.with_name("protocol.json")) or d["rows"]!=sha(attribution.with_name("per-view.json"))
                or source["confirmation"]!=sha(confirm) or source["per_view"]!=sha(confirm.with_name("per-view.json"))):
            raise ValueError("Shader control inputs changed")
        lines+=["","## 固定 RGB 拟合后的同一份模型，仅切换着色","",
                "三景 113 个原有改灯视角，16 SPP。同一场景两臂共享 PLY、相机、灯况、原生渲染器与去噪。差值为微表面减漫反射；各自重新训练的 800 步对照在上文另列。","",
                "|场景|范围|同 PLY 漫反射 MAE|微表面 MAE|配对差及 95% 区间|","|---|---|---:|---:|---|"]
        raw_shader=read(attribution.with_name("per-view.json"))
        for scene,v in d["scenes"].items():
            a,b=[v["means"][k] for k in ("rgb_arm_as_lambert","rgb_arm")]
            reference=samples[scene]["rgb_arm"]
            control=raw_shader[scene]["control"]
            if set(control)!=set(reference) or any(abs(np.mean([row[k] for row in control.values()])-a[k])>1e-8 for k in ("linear_mae","psnr","lpips","hdr_flip")):
                raise ValueError("Unable to reconstruct same-model control")
            for key in ("linear_mae",*a["regions"]):
                s,t=(a[key],b[key]) if key=="linear_mae" else (a["regions"][key]["mae"],b["regions"][key]["mae"])
                pair=v["paired"][key];lo,hi=pair["ci95"]
                if abs((t-s)-pair["delta"])>1e-8: raise ValueError(key)
                lines.append(f"|{scene}|{key}|{s:.5f}|{t:.5f}|{t-s:+.5f} [{lo:+.5f}, {hi:+.5f}]|")
        lines+=["","[同模型对照收据与区间](../shader-only/completed.json) · [逐相机分数和 EXR 指纹](../shader-only/per-view.json)"]
        lines+=["","16 SPP 时，在同一份 RGB 拟合模型上改用 Lambert，112/113 个相机的全图 MAE 下降。三景中，微表面训练方案相对于独立拟合的漫反射对照都有收益。该收益涉及拟合出的参数，不能单独归因于推理时使用微表面着色。"]
    spot=root/"shader-only-64/completed.json"
    if spot.is_file():
        data=read(spot)
        protocol=read(spot.with_name("protocol.json"))
        if (data["rows"]!=sha(spot.with_name("per-view.json")) or data["protocol"]!=sha(spot.with_name("protocol.json"))
                or protocol["history"]!=sha(out/"existing-per-view.json") or protocol["regions"]!=sha(out/"kitchen-regions.json")
                or protocol["crops"]!=sha(root/"metal-review/crops.json")):
            raise ValueError("64-SPP spot inputs changed")
        lines+=["","## 在 64 SPP 复核同模型着色","",
                "沿用各景扫描的四个相机，Kitchen 另含三个按金属覆盖四分位选定的相机。相机身份在本次 64 SPP 的对照预测生成前固定。","",
                "|场景|相机|同 PLY 漫反射 MAE|微表面 MAE|微表面 MAE 更低的视角|","|---|---:|---:|---:|---:|"]
        for scene,case in data["scenes"].items():
            l,p=[case["means"][arm]["linear_mae"] for arm in ("rgb_arm_as_lambert","rgb_arm")]
            pair=case["paired"]["linear_mae"]
            if abs(p-l-pair["delta"])>1e-9 or case["count"]!=len(protocol["cameras"][scene]):raise ValueError(scene)
            lines.append(f"|{scene}|{case['count']}|{l:.5f}|{p:.5f}|{pair['pbr_lower']}/{case['count']}|")
        v=data["scenes"]["kitchen"]
        details=[]
        for k,label in (("metal","真金属"),("metal_highlight","最亮 10% 金属")):
            l,p=[v["means"][arm]["regions"][k]["mae"] for arm in ("rgb_arm_as_lambert","rgb_arm")]
            details.append(f"{label} MAE 从 {l:.5f} 变为 {p:.5f}")
        lines+=["","Kitchen 从同 PLY 漫反射切至微表面时，"+"，".join(details)+"。[64 SPP 复核与相机区间](../shader-only-64/completed.json)"]
    lines+=["","## 复核数据","","[各档评分、配对区间和目标](results.json) · [计时相机逐帧分数](timed-per-view.json) · [五景逐相机历史分数，含 1024 SPP 代表角](existing-per-view.json) · [原生金属掩码计数与误差](kitchen-regions.json) · [源 EXR 指纹](input-sha256.json)","",
            "[Kitchen 全景](kitchen.webp) · [Livingroom](livingroom.webp) · [真实 LectureRoom](lectureroom.webp)"]
    if (out/"material-response.pdf").is_file():
        lines+=["","[三景与真金属的 64 SPP 效应图](material-response.png) · [矢量 PDF](material-response.pdf)。点为配对差，区间为按相机重采样 5,000 次的 95% 百分位区间。左图为仅用 RGB 拟合的 PBR 减对应基线，右图为相同监督条件下 PBR 减 Lambert。区域误差按有效像素加权。"]
    review=root/"metal-review"
    if (review/"crops.json").is_file():
        crops=read(review/"crops.json")["cameras"]
        if len(crops)!=3 or min(c["crop_metal_pixels"] for c in crops.values())<=0:raise ValueError("Invalid metal crops")
        lines+=["","[Kitchen 金属区域的五组预测、真值与掩码](../metal-review/kitchen-metal.webp) · [裁剪坐标和金属覆盖](../metal-review/crops.json)。按有效相机金属覆盖的四分位选图，掩码中白色和橙色分别表示一般金属和亮度最高的 10% 金属。旧扫描包的单相机局部图没有金属像素，论文图使用此处列出的三个有效相机。"]
    lines+=["","## 新合成场景","",
            "Alloy Gallery 的 48 个相机、3 个独立 Cycles 灯况和 4 类同形同色材质已发布，共 144 张 RGB 真值。源场景、划分、逐图哈希和测试用途见[数据说明](../alloy-gallery/README.md)。本报告的模型比较来自原有场景和已发布的 Metal Studio。"]
    (out/"实验结果.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


if __name__=="__main__":main()
