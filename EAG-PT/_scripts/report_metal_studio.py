"""Publish compact, reproducible Stage 2 evidence from completed Linux receipts."""
import argparse
from pathlib import Path
import numpy as np
from _scripts.kitchen_render_comparison import save, sha256
from _scripts.metal_studio_fit import read


def number(value, digits=5):
    return "—" if value is None else f"{value:.{digits}f}"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    run, output=args.run.resolve(),args.output
    scores={str(s):read(run/f"score{s}/summary.json") for s in (64,1024)}
    lock=read(run/"frozen/lock.json")
    material=read(run/"test-material/results.json")
    cache=read(run/"l0-cache/summary.json")
    material_pairs=read(run/"test-material/material-paired.json")
    for pair in material_pairs.values():
        for estimate in pair.values():
            if estimate is not None:
                estimate["worst"]={frame:estimate["per_frame"][frame] for frame in estimate["worst"]}
                del estimate["per_frame"]
    for result in [*scores.values(), material, cache]:
        h=result.get("lock",result.get("lock_sha256"))
        if h!=sha256(run/"frozen/lock.json"):
            raise ValueError("Score tables are for a different model lock")
    output.mkdir(parents=True,exist_ok=False)
    decision=scores["64"]["decision"]
    per_pair={}
    for spp,table in scores.items():
        per_pair[spp]={}
        for name,lights in table["paired"].items():
            per_pair[spp][name]={}
            for light,row in lights.items():
                per_pair[spp][name][light]={metric:None if data is None else {
                    "delta":data["delta"],"ci95":data["ci95"],
                    "worst":{cam:data["per_frame"][cam] for cam in data["worst"]}} for metric,data in row.items()}
    budget={}
    for link in sorted(run.rglob("*")):
        if not link.is_symlink() or not (link.resolve().parent/"exit.json").is_file():
            continue
        resource=read(link.resolve().parent/"exit.json")
        budget[str(link.relative_to(run))]=resource
    invalid=[]
    for receipt in sorted(run.glob("attempts/*/invalid-emitter-mask-receipt.json")):
        invalid.append({"attempt":receipt.parent.name,"failure":read(receipt),"resources":read(receipt.parent/"exit.json")})
    trained=[key for key in ("ar","metal30","metal400","lambert","rgb_arm","rgb_lambert") if (run/key).exists()]
    training={}
    for stage in ("stage0","official-fit"):
        trace=run/stage/"training-trace.json"
        updates=read(trace)
        training[stage]={"updates":len(updates),"first_loss":updates[0]["loss"],"final_loss":updates[-1]["loss"],
                         "unique_cameras":len(set(s["camera"] for s in updates)),"trace_sha256":sha256(trace)}
    for arm in trained:
        receipt=read(run/arm/"receipt.json")
        training[arm]={key:receipt[key] for key in ("source_sha256","output_sha256","learning_rate","gaussians",
            "seconds_training","peak_torch_allocated_bytes","passed","balanced_mae_delta","negative_mae_delta",
            "phase1_sha256","code_commit") if key in receipt}
        training[arm]["steps_json_sha256"]=sha256(run/arm/"steps.json")
        training[arm]["camera_sequence"]=receipt["sequence"]
    save(output/"metal-studio-results.json",{"linux_run":str(run),"identity":read(run/"identity.json"),
         "transport":read(run/"transport-decision.json"),"lock":lock,"training":training,"compute":budget,
         "invalid_attempts":invalid,
         "material":material,"paired_material":material_pairs,"l0_single_bounce_cache":cache,"decision":decision,"paired":per_pair,
         "scores":{s:t["models"] for s,t in scores.items()},
         "full_summary_sha256":{s:sha256(run/f"score{s}/summary.json") for s in scores}})
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,grid=plt.subplots(2,3,figsize=(11,6.3),constrained_layout=True)
    axes=list(grid.flat)
    for ax,which,ylabel in zip(axes[:3],(("ar","lambert"),("metal30","metal400"),("rgb_arm","rgb_lambert")),
                               ("AOV smooth L1","Class-balanced Metallic smooth L1","RGB PQ L1")):
        for arm in which:
            if arm not in trained:
                continue
            steps=read(run/arm/"steps.json")
            y=np.asarray([s.get("loss",s.get("pq")) for s in steps])
            window=min(len(y),12)
            line,=ax.plot(np.arange(1,len(y)+1),y,alpha=.19,lw=.7)
            ax.plot(np.arange(window,len(y)+1),np.convolve(y,np.ones(window)/window,mode="valid"),
                    color=line.get_color(),label=arm)
        ax.set_yscale("log")
        ax.set_xlabel("Optimizer update")
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=8)
    for ax,arm,label in zip(axes[3:5],("stage0","official-fit"),("Radiant reconstruction loss","Official diffuse loss")):
        y=np.array([s["loss"] for s in read(run/arm/"training-trace.json")])
        window=min(len(y),120 if arm=="stage0" else 12)
        ax.plot(np.arange(1,len(y)+1),y,alpha=.2,lw=.6)
        ax.plot(np.arange(window,len(y)+1),np.convolve(y,np.ones(window)/window,mode="valid"),lw=1)
        ax.set_xlabel("Optimizer update")
        ax.set_ylabel(label)
        ax.set_yscale("log")
    fig.delaxes(axes[5])
    fig.savefig(output/"metal-studio-loss.png",dpi=160)
    plt.close(fig)
    lines=["# Metal Studio 独立材质与改灯验证","",
           f"全量切分为 320 个训练、30 个开发和 50 个最终测试相机。64 SPP 统计使用全部测试相机，"
           f"1024 SPP 抽查使用 {', '.join(lock['representatives'])}。"]
    verdict="通过" if decision["adopted"] else "未通过"
    lines+=["",f"有监督 ARM 的材质与三灯位联合采纳条件{verdict}。"]
    for name,label in (("arm-lambert","有原生材质监督"),("rgb_arm-rgb_lambert","仅原光 RGB 监督")):
        if name not in per_pair["64"]:
            continue
        scores_l2=per_pair["64"][name]["L2"]
        def delta(metric):
            record=scores_l2[metric]
            if record is None:
                return "无有效像素"
            return f"{record['delta']:+.6f}（95% 区间 {record['ci95'][0]:+.6f} 至 {record['ci95'][1]:+.6f}）"
        lines+=["",f"{label}时，独立改灯 L2 上 PBR 减去同预算 Lambert 的去噪线性 MAE 差为 {delta('mae')}，"
                f"真金属区域为 {delta('metal_mae')}。负差表示 PBR 的误差更小。"]
    screen=training["metal30"]
    if "balanced_mae_delta" in screen:
        lines+=["",f"30 步筛选相对 0.05 初始化，训练集类别平衡 MAE 改变 {screen['balanced_mae_delta']:+.6f}，"
                f"负类 MAE 改变 {screen['negative_mae_delta']:+.6f}，允许的负类绝对增幅为 0.05。"]
    if "psnr_deltas" in decision:
        lines+=["", "ARM 相对 AR 的 L0/L1/L2 去噪 PSNR 差值依次为 "+
                "、".join(number(decision["psnr_deltas"][l],3) for l in ("L0","L1","L2"))+" dB，逐灯下限均为 −0.2 dB。"]
    lines+=["","## 留出材质结果","",
            "| 模型 | BaseColor MAE | Roughness MAE | 边界 MAE | 内部 MAE | 金属正类 MAE | 负类 MAE | 召回率 | IoU |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for arm in ("ar","arm","rgb_arm","constant","lambert","rgb_lambert","b0"):
        if arm not in material["models"]:
            continue
        data=material["models"][arm]
        full=arm in ("ar","arm","rgb_arm","constant")
        v=list(data["materials"].get(k) if i==0 or full else None for i,k in enumerate(
            ("basecolor_linear_mae","roughness_mae","roughness_boundary_mae","roughness_interior_mae")))
        v += [data["metal"].get(k) if full else None for k in ("mae_gt_positive","mae_gt_negative","recall","iou")]
        lines.append("| "+arm+" | "+" | ".join(number(x) for x in v)+" |")
    lines+=["","## 三灯位配对","","Lambert 的两个条件分别使用有监督 BaseColor 和仅原光 RGB 拟合的 BaseColor。"
            "arm_lambert 在冻结的完整 ARM 上仅切换着色函数。b0 使用归档原生实现训练漫反射和进行路径追踪。",
            "","| SPP | 模型 | 灯 | 去噪 HDR MAE | 真金属 MAE | 改灯变化量 MAE | noisy PSNR | 去噪 PSNR | LPIPS | HDR-FLIP |",
            "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for spp,table in scores.items():
        for arm,lights in table["models"].items():
            for light,v in lights.items():
                d=v["denoised"]
                vals=[d["mae"],d["metal_mae"],d.get("light_delta_mae"),v["noisy"]["psnr"],d["psnr"],d["lpips"],d["hdr_flip"]]
                lines.append("| "+" | ".join([spp,arm,light]+[number(x) for x in vals])+" |")
    lines+=["","## 原光单反弹入射缓存","",f"在冻结的 {cache['checkpoint']} 上使用 12 个原光训练相机估计 RGB 系数 "+
            "、".join(number(v,4) for v in cache["gain"])+"。同一份 64 SPP 单反弹缓冲在 50 个留出角分别应用开关。",
            "","| 指标 | 关闭 | 开启 | 开启减关闭 | 配对 95% 区间 |","|---|---:|---:|---:|---|"]
    for key,label in (("linear","线性 RGB MAE"),("pq","PQ L1")):
        value=cache["metrics"][key]
        lines.append(f"| {label} | {number(value['off'])} | {number(value['on'])} | {number(value['delta'])} | "+
                     " 至 ".join(number(x) for x in value["on_minus_off_ci95"])+" |")
    reference=cache["cycles_reference"]
    lines+=["","## 光照参考一致性","",f"全量参考的线性组合 L0 − 0.25 L1 − 0.5 L2 的最大绝对值为 "
            f"{reference['max_abs_L0_minus_0.25L1_minus_0.5L2']:.6g}。下表比较开发角上独立 Cycles 重渲与分光重建。",
            "","| 注册开发帧 | 灯位 | 线性 MAE | 最大通道均值相对偏差 |","|---|---|---:|---:|"]
    for frame,lights in reference["independent_native_rerender_vs_light_group"].items():
        for light,val in lights.items():
            lines.append(f"| {frame} | {light} | {number(val['linear_mae'],6)} | "+
                         f"{100*val['max_channel_mean_fraction']:.3f}% |")
    lines+=["","## 计算与复核","",f"冻结版本 {lock['commit']}。完整 PLY、EXR、逐步相机与损失、分相机指标位于 Linux 的 `{run}`。"
            "模型指纹、采纳门槛、按视角配对的 95% bootstrap 区间、最差视角和逐任务耗时见配套 JSON。"
            "资源表的进程显存是每两秒采样得到的峰值。",
            "","![各次独立材料训练的损失曲线](metal-studio-loss.png)",""]
    for entry in invalid:
        reason=entry["failure"]
        lines+=[f"首次几何尝试耗时 {entry['resources']['seconds']/60:.2f} 分钟。派生的 {reason['bad_derived_masks']} 张"
                f"发光掩码在 {reason['bad_mask_pixels']:,} 个像素上偏离原生发光标签，第 {reason['first_nonfinite_update']} "
                f"次更新出现无穷损失。修复单通道 EXR 写入并逐像素核验后，正式各组使用从同一份初始点云重新训练的几何。",""]
    (output/"metal-studio-results.md").write_text("\n".join(lines),encoding="utf-8")


if __name__=="__main__":
    main()
