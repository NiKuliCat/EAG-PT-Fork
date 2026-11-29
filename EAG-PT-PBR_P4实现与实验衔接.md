# EAG-PT-PBR P4 实现与实验衔接

## 初始实现状态（历史记录）

本次代码在 `d8c6e6a` 基线上实现 P4 renderer，不需要重新训练 Stage 0、Stage 1 或 Stage 2。

初始端点修复使用以下版本。

```text
功能基线：2ec8b45
修复前代码 HEAD：b11b468
```

`b11b468` 只增加诊断文档；其中的代码仍是 `bfde8f5` 对实验性提交
`0966990` 的显式回退，功能等价于 `2ec8b45`。

已完成：

- Disney diffuse/GGX 混合采样；
- power-weighted emitter CDF；
- emissive 大于 `0.1` 的 Gaussian 才进入 emitter CDF；
- 截断到 3 sigma 的二维 Gaussian emitter 采样；
- emitter next-event estimation；
- Gaussian shadow transmittance；
- light/BSDF power-heuristic MIS；
- 第 4 个 bounce 起的 Russian roulette；
- emission/direct/indirect/shadow 分解；
- camera 0/200 原始帧号选择和命名；
- 原灯、关闭 emitter、修改 emitter 颜色/强度三种场景；
- CPU BRDF/PDF/MIS/CDF 单元测试。

## 已完成的 P4 诊断

使用 Stage 2 PLY、camera 0/200、16 SPP/7 bounce 得到：

| 配置 | 平均去噪 PSNR | 平均 LPIPS | 结论 |
|---|---:|---:|---|
| Disney，NEE/MIS/RR 全开 | 27.16 dB | 0.3026 | 当前 P4 基线，数值稳定但质量不足 |
| Disney，NEE 开、MIS/RR 关闭 | 17.84 dB | 0.2231 | NEE 估计与 BSDF 命中 emitter 存在重复/不匹配，仅作诊断 |
| Disney，NEE/MIS 关闭 | 33.88 dB | 0.0629 | 说明 BRDF/sampler 基本可用，回归来自 NEE 路径 |

64 SPP/7 bounce 当前 P4 基线：

```text
camera 0/200 平均 PSNR：26.26 dB
平均 LPIPS：0.3199
平均 FLIP：0.2032
平均耗时：14.99 s/view
decomposition error：约 6e-8
```

分量统计显示 camera 0/200 的首跳 `shadow` 均值约为 `0.045`，而 `direct` 无明显火点；`indirect` 曾出现极端值（16 SPP camera 0 最大约 `505.59`）。因此当前主要问题是 Gaussian 阴影可见性和 BSDF-hit-emitter PDF 配对，而不是 BRDF 本身。

实验性提交 `0966990` 将 shadow ray 两端 margin 改为接近 `0.2`，结果 16 SPP/7 bounce 去噪 PSNR 降至 `5.70 dB`，已由 `bfde8f5` 回退。后续禁止再次采用全局 `0.2` shadow margin。

这一轮在 Windows 完成了 Python 测试和静态检查。后续 Linux 实测见本文末尾的 Kitchen 已验收基线。

## 固定输入

```text
dataset:
data/dataset-kitchen

Stage 2 PLY:
_output/pbr-stage2-full/optimized-2d-gaussians_pbr_arm.ply
```

Linux 上已修正的 `data/dataset-kitchen/transforms.json` 不要被原始文件覆盖。

## Linux 重新编译

从仓库根目录执行：

```bash
conda activate EAG-PT

python -m unittest discover -s EAG-PT/tests -v

cd EAG-PT-tracer
TORCH_CUDA_ARCH_LIST=8.9 \
  pip install . -v --no-build-isolation --force-reinstall --no-deps

cd ../EAG-PT
python - <<'PY'
import eag_pt_tracer_optix

renderer = eag_pt_tracer_optix.SampleRenderer()
for name in ("nobounce", "materialpass", "singlebounce", "pathtracing"):
    print(name, hasattr(renderer, name))
PY
```

四项均应为 `True`。

## 分级验证

以下命令均从 `EAG-PT/` 目录执行。参数依次为：dataset、PLY、SPP、bounce、
场景编号、输出名、排除 source、排除 target、启用 RR。后三项默认分别为
`true true false`。

### 1 SPP / 1 bounce

```bash
bash _scripts/pbr-p4-validation.sh \
  data/dataset-kitchen \
  _output/pbr-stage2-full/optimized-2d-gaussians_pbr_arm.ply \
  1 1 0 pbr-p4-smoke
```

检查两个原始帧的 total、direct、indirect、emission、shadow、BaseColor、Roughness、Metallic 均已输出。

### 16 SPP / 2 bounce

```bash
bash _scripts/pbr-p4-validation.sh \
  data/dataset-kitchen \
  _output/pbr-stage2-full/optimized-2d-gaussians_pbr_arm.ply \
  16 2 0 pbr-p4-medium
```

`_records.py` 中每个 `decomposition_errors` 必须小于 `1e-4`。

### 64 SPP / 7 bounce

```bash
bash _scripts/pbr-p4-validation.sh \
  data/dataset-kitchen \
  _output/pbr-stage2-full/optimized-2d-gaussians_pbr_arm.ply \
  64 7 0 pbr-p4-bounce7
```

与 P3 camera 0 基线对照：noisy PSNR 14.90 dB、denoised PSNR 36.22 dB、15.01 秒。

### emitter 场景

场景 `900` 仅将 `emissives` 置零；场景 `901` 仅修改 emitter radiance，不修改 PBR 材质。

```bash
bash _scripts/pbr-p4-validation.sh \
  data/dataset-kitchen \
  _output/pbr-stage2-full/optimized-2d-gaussians_pbr_arm.ply \
  16 2 900 pbr-p4-emitter-off

bash _scripts/pbr-p4-validation.sh \
  data/dataset-kitchen \
  _output/pbr-stage2-full/optimized-2d-gaussians_pbr_arm.ply \
  16 2 901 pbr-p4-emitter-warm
```

关闭 emitter 后，无环境光场景应接近黑色；三个 material pass 在场景 0/900/901 之间应逐像素一致。

### 1024 SPP / 7 bounce

仅在 64 SPP 验收后执行：

```bash
bash _scripts/pbr-p4-validation.sh \
  data/dataset-kitchen \
  _output/pbr-stage2-full/optimized-2d-gaussians_pbr_arm.ply \
  1024 7 0 pbr-p4-final
```

## Source/target Gaussian 排除修复

本轮在修复前代码基线上增加两个运行时开关，默认均开启：

```text
PBR_PT_EXCLUDE_SHADOW_SOURCE=true
PBR_PT_EXCLUDE_SHADOW_TARGET=true
```

- source ID 使用当前聚合表面的 dominant surfel；首跳来自 camera hit，后续随
  BSDF bounce 更新；
- target ID 使用本次 emitter sampling 返回的准确 surfel；
- 两个 ID 只在 shadow transmittance 累积阶段按 ray-local 方式跳过；
- 其他 Gaussian 仍按原 opacity 和 Gaussian 权重累计透射率；
- shadow ray 的 `tmin/tmax` 和全局 `1e-5` epsilon 保持不变，不恢复 `0966990`
  的大端点 margin。

`_records.py` 新增逐相机 noisy PSNR、shadow mean/min/max、direct mean/max、
indirect mean/max、frame ID 和两个排除开关，便于先诊断可见性和能量，再比较
最终图像指标。

### 固定三组消融

三组均固定 `16 SPP / 7 bounce / NEE on / MIS on / RR off`，使用同一 commit
和同一 tracer 构建：

```bash
# A0：不排除端点
bash _scripts/pbr-p4-validation.sh \
  data/dataset-kitchen \
  _output/pbr-stage2-full/optimized-2d-gaussians_pbr_arm.ply \
  16 7 0 pbr-p4-shadow-a0-baseline false false false

# A1：仅排除 source
bash _scripts/pbr-p4-validation.sh \
  data/dataset-kitchen \
  _output/pbr-stage2-full/optimized-2d-gaussians_pbr_arm.ply \
  16 7 0 pbr-p4-shadow-a1-source true false false

# A2：排除 source 和 target
bash _scripts/pbr-p4-validation.sh \
  data/dataset-kitchen \
  _output/pbr-stage2-full/optimized-2d-gaussians_pbr_arm.ply \
  16 7 0 pbr-p4-shadow-a2-source-target true true false
```

正式执行三组消融前，先运行 source+target 的 1 SPP/1 bounce smoke test：

```bash
bash _scripts/pbr-p4-validation.sh \
  data/dataset-kitchen \
  _output/pbr-stage2-full/optimized-2d-gaussians_pbr_arm.ply \
  1 1 0 pbr-p4-shadow-smoke true true false
```

先比较 `shadow_means`、`direct_means/direct_maxs` 和 `indirect_maxs`，再比较
noisy/denoised PSNR、LPIPS 与 FLIP。若 source 或 target 排除没有改变 shadow
统计，停止扩大实验并检查 ID 传播。

验证脚本会拒绝覆盖同名日志或 `_output` 目录；重跑时必须使用新的输出名。

### 后续门槛

只有 A2 数值稳定且优于 A0，才执行 `64 SPP / 7 bounce`：

```bash
bash _scripts/pbr-p4-validation.sh \
  data/dataset-kitchen \
  _output/pbr-stage2-full/optimized-2d-gaussians_pbr_arm.ply \
  64 7 0 pbr-p4-shadow-a2-64spp true true false
```

达到 camera 0 noisy PSNR `>= 16.90 dB`、denoised PSNR `>= 35.7 dB`、单视角
耗时 `<= 37.5 s` 后，再进入 1024 SPP 最终验证。

Windows 只执行 Python 单元测试、compileall、接口一致性和 diff 检查；
CUDA/OptiX 编译、smoke test 与上述数值结果均保持“Linux 待验证”。

2026-09-05 Windows 静态验证结果：

```text
python -m unittest discover -s EAG-PT/tests -v：通过（7 tests）
python -m compileall EAG-PT：通过
bash -n EAG-PT/_scripts/pbr-p4-validation.sh：通过
两个新增布尔参数的 argparse 覆盖测试：通过
git diff --check：通过
CUDA/OptiX 编译与数值实验：Linux 待验证
```

## 端点消融后的诊断计划（历史记录）

source/target 排除消融完成后，再逐项处理，不能与本轮混合：

1. 重新核对 emitter `Le`、Gaussian opacity、截断 Gaussian area PDF 的乘法关系，确保 NEE 只包含一次发光权重。
2. 对 BSDF 命中 emitter：当前 `trace_forth_with_material` 聚合多个 Gaussian，但 MIS 使用 dominant surfel 的单一 PDF。应改为与实际命中/聚合语义一致的 light PDF，或在验证阶段暂时关闭该 MIS 分支做对照。

每次只改一个因素，固定执行：

```text
16 SPP / 7 bounce / NEE on / MIS on / RR off
```

验收顺序：先看 `shadow mean` 和 `direct mean`，再看 PSNR；不要因为 decomposition error 很小就判定采样正确。

## 验收条件

- 所有输出无 NaN/Inf；
- `decomposition_errors < 1e-4`；
- shadow 全部位于 `[0,1]`；
- 64 SPP camera 0 noisy PSNR 至少达到 16.90 dB；
- 64 SPP camera 0 denoised PSNR不低于 35.7 dB；
- 64 SPP / 7 bounce 单视角耗时不超过 37.5 秒；
- 1024 SPP camera 0/200 平均 PSNR 不低于 35.78 dB；
- emitter 修改不改变 BaseColor、Roughness、Metallic pass；
- `nobounce` 回归结果与 P3 基线一致。

P4 通过后再实施材质邻域平滑、singlebounce roughness/metallic backward 和 PBR render loss。

## Kitchen 已验收基线与下一步计划（2026-11-29）

Kitchen 的 A8 在帧 0 和 200 完成了图像质量、改灯和 P3 兼容性验收。使用同一份 Stage 2 PLY、`tmin=0.01`、7 bounce、NEE/MIS 开启、RR 关闭。

| 验收项 | Linux 实测 |
|---|---|
| 64 SPP，帧 0 | 原始 PSNR 22.68 dB，去噪 PSNR 38.13 dB，22.61 s |
| 1024 SPP，帧 0 / 200 | 去噪 PSNR 38.29 / 38.17 dB，平均 38.23 dB |
| 改灯，场景 0 / 900 / 901 | 关灯输出为零，暖光渲染变化，三个材质 pass 逐像素一致 |
| P3 `d8c6e6a` 0-bounce | 两帧七个缓冲区逐值一致 |

1024 SPP 的运行名为 `pbr-p4-20261129-173748-a8-tmin0p01-1024spp-184500`。原验收使用 `cf24984` 加 Linux 结果目录中的 `a8-cf24984.patch`，并通过 `EAG_P4_DIAG_SHADOW_TMIN=0.01` 显式配置。`0.01` 是根据这两个 Kitchen 视角选出的场景距离。新视角和其他场景的证据需单独记录。

### 本批次交付

1. **固化 A8 评估基线。** 接入逐发光 Gaussian 的 BSDF 命中 MIS 权重及 3σ PDF 范围检查。把阴影源端起点接入 Python、C++ 和 OptiX，记录实际参数。Kitchen 固定复现实验显式使用 `0.01`。验证入口支持帧号列表，指定帧号缺失时报错。Linux 先复跑帧 0 / 200 的 16 / 64 SPP，再补未参与调参的 Kitchen 测试视角，并执行 CUDA import、forward、backward 和有限值 smoke 检查。
2. **Stage 1 Roughness 平滑对照。** 用同一份 Stage 0 PLY、训练切分、相机采样种子和迭代预算分别跑 AOV-only 与 AOV + Roughness 平滑。基于固定几何预计算稀疏邻接，用距离和法向筛选相邻表面。先用 20–50 步检查训练和显存，再各跑 400 步。记录留出视角的 Roughness MAE、区域内波动和边界误差，同时记录 BaseColor MAE、耗时和显存。通过后再考虑 Metallic 平滑。

第二合成场景先核验 PBR AOV、相机、Stage 2 PLY 和配套重光照 GT。后续单独验证 `singlebounce` 的 BaseColor、Roughness、Metallic 梯度，再接入 PBR 渲染损失。每轮使用同一份已验证的 A8 配置做重光照评估。

### 正式 A8 的 Linux 回归入口

在 `EAG-PT-Fork/` 目录激活现有 `EAG-PT` 环境，用当前代码重编 tracer。下面的架构参数适用于此前验收使用的 RTX 4090。

```bash
conda activate EAG-PT
(
  cd EAG-PT-tracer &&
  TORCH_CUDA_ARCH_LIST=8.9 python -m pip install . -v --no-build-isolation \
    --force-reinstall --no-deps --no-cache-dir
)
cd EAG-PT
python -m _scripts.pbr_materialpass_smoke
```

第 10、11 个脚本参数分别是阴影源端起点和可选的测试帧号列表。`0.01` 通过正式参数 `PBR_PT_SHADOW_TMIN` 传递，`_records.py` 记录实际配置及帧号。按完整验收条件核对渲染结果，独立帧用于检查偏差和遮挡细节。

```bash
dataset=data/dataset-kitchen
stage2=_output/pbr-stage2-full/optimized-2d-gaussians_pbr_arm.ply
tag=$(date +%Y%m%d-%H%M%S)

(
  set -e
  for spp in 16 64; do
    bash _scripts/pbr-p4-validation.sh "$dataset" "$stage2" \
      "$spp" 7 0 "pbr-a8-replay-${spp}spp-${tag}" true true false 0.01 0,200
  done

  bash _scripts/pbr-p4-validation.sh "$dataset" "$stage2" \
    16 7 0 "pbr-a8-heldout-${tag}" true true false 0.01 40,120,240,320
)
```

### Stage 1 平滑对照入口

在 `EAG-PT/` 中把 `stage0` 设为这份 Kitchen 数据对应的 Stage 0 几何和辐射 PLY。短跑通过后用新输出名执行正式对照。两组都使用相同的输入和训练步骤，AOV-only 权重为 `0`，平滑组权重为 `0.05`。

```bash
stage0='_output/<Stage 0 运行目录>/<checkpoint>.ply'
tag=$(date +%Y%m%d-%H%M%S)
bash _scripts/pbr-stage1-comparison.sh data/dataset-kitchen "$stage0" \
  30 "kitchen-stage1-smoke-${tag}" 0.05 40,120,240,320 &&
bash _scripts/pbr-stage1-comparison.sh data/dataset-kitchen "$stage0" \
  400 "kitchen-stage1-full-${tag}" 0.05 40,120,240,320
```

每组保存 PLY 和 `pbr-training.json`，对照入口保存留出视角的 `comparison.json`。`roughness_flat_gradient_mae` 衡量平坦区域相邻像素 Roughness 差值的误差，边界与内部 MAE 使用同一套 GT 区域掩码。训练峰值显存采用 PyTorch 分配统计。

### 本批次 Linux 实测结果（2026-11-29）

正式 A8 完成 OptiX 材质 pass 的单 Gaussian forward/backward smoke。Kitchen 帧 0 和 200 的 64 SPP 回放使用 `PBR_PT_SHADOW_TMIN=0.01`。两帧原始 PSNR 为 22.68 / 24.16 dB，去噪 PSNR 为 38.13 / 37.37 dB，分解误差为 `6.16e-8` / `5.21e-8`，与临时 A8 的记录逐值一致。独立视角的两组 `tmin` 指标待补记。

Stage 1 的 400 步对照使用 `_output/pbr-stage0-full/iter30000-plys/optimized-2d-gaussians.ply`，评估帧为 `0040-0045`、`0120-0045`、`0240-0045`、`0320-0045`。`0.05` 和 `0.01` 的结果分别位于 `_output/kitchen-stage1-full-20261129-203032/comparison.json` 和 `_output/kitchen-stage1-smooth001-20261129-203615/comparison.json`。两次 AOV-only 的误差在报告精度下相同，表中使用首次对照的训练耗时。

| 指标 | AOV-only | 平滑权重 0.05 | 平滑权重 0.01 |
|---|---:|---:|---:|
| BaseColor 线性 MAE | 0.008807 | 0.008807 | 0.008807 |
| Roughness 整体 MAE | 0.009227 | 0.009370 | 0.009176 |
| Roughness 边界 MAE | 0.042128 | 0.045245 | 0.043478 |
| Roughness 内部 MAE | 0.007792 | 0.007805 | 0.007680 |
| Roughness 平坦区梯度 MAE | 0.000898 | 0.000803 | 0.000792 |
| 训练循环耗时 | 16.51 s | 16.63 s | 16.66 s |
| PyTorch CUDA 峰值分配 | 178.3 MiB | 192.5 MiB | 192.5 MiB |

两组平滑都构建了 322,788 条邻接边，用时 0.22 / 0.21 s。相对 AOV-only，`0.05` 的平坦区梯度 MAE 下降约 10.6%，边界 MAE 上升约 7.4%，整体 MAE 上升约 1.5%。`0.01` 的平坦区梯度 MAE 下降约 11.8%，内部 MAE 下降约 1.4%，整体 MAE 下降约 0.6%，边界 MAE 仍上升约 3.2%。

后续渲染损失对照以 AOV-only 为训练基线，`0.01` 作为平滑候选，`0.05` 作为权重消融。下一步先固定单反弹的采样方向和采样 PDF，对 BaseColor、Roughness、Metallic 分别做有限差分验证，再验证 OptiX backward。新的材质平滑实验优先检查材质边界附近的邻接权重。

### 单反弹材质梯度验证

通过 `Differentiable_EAG_OptiX_singlebounce(..., fixed_proposal=True)` 启用验证路径。每个像素使用可重放的余弦半球采样，固定几何、入射辐亮度、采样方向及 PDF。CPU 参考先用中心有限差分验证 Disney BRDF 的 BaseColor RGB、Roughness 和 Metallic 五个分量。OptiX 再用一个接收面、一个发光面和一个相机像素验证完整的 forward/backward，包括从像素梯度经 Gaussian 混合权重回传到接收面。发光面用固定辐亮度供光，它的三个材质属性梯度应为零。

在 Linux 重建 OptiX 扩展并激活 `EAG-PT` 环境后，从仓库的 `EAG-PT/` 目录执行下面三条检查命令。

```bash
python -m unittest discover -s tests -v
python -m _scripts.pbr_materialpass_smoke
python -m _scripts.pbr_singlebounce_gradient_smoke
```

单反弹检查使用 256 SPP 和 `0.002` 的有限差分步长，接收面的比较容差为 `rtol=0.02`、`atol=3e-4`。CPU 参考测试已通过，OptiX 数值与扩展构建待 Linux 实测。GPU 验证通过后，从 Kitchen 的 AOV-only checkpoint 启动小规模渲染损失对照，记录留出视角的渲染和材质指标。
