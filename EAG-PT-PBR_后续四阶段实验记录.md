# EAG-PT PBR 后续四阶段实验记录

本轮从 `b4663cbfdd7f85d4e631e17798bdb48491370039` 的已验 Kitchen 和 Livingroom 结果出发。训练机为 `eag-linux` 的 RTX 4090，Linux 实验根目录为 `/home/slam/EAG-PT/Kitchen-render-loss/EAG-PT/_output/roadmap-v1/`。下表以已写出的结果文件为准。[实验路线与晋级条件](EAG-PT-PBR_后续实验路线.md)

| 阶段 | 已验证 | 完成该阶段还需取得的证据 |
|---|---|---|
| 一 A，独立金属场景 | Metal Studio 完整发布。400 个相机共享三灯位姿，320/30/50 个训练、开发、测试身份互斥。4,404 份 EXR 已全部解码。 | 已通过数据门。 |
| 一 B，Kitchen 原光 HDR | 八帧复算、四个开发视角、两个 1024 SPP 代表视角的双种子、Cycles 参考和单因素修复筛选均已完成。 | 已发布 `kitchen-hdr/freeze.json`，继续采用原 ARM 和原渲染器。 |
| 二，独立材质恢复 | 首轮几何发现派生掩码错误，修正后 350/350 张逐像素相符，重新做的几何和材质梯度预检通过。正式训练已从原点云重开。 | 正式几何验收、30 步门、适用的 400 步运行、盲测材质与三灯对照。 |
| 三，五场景 | 相机切分和监督条件已登记。FR 的两个原光场景及 LectureRoom 三灯完成本地数据核查。Kitchen/Livingroom 的冻结几何与材质逐字段核对。 | 各景 B0、同预算 Lambert/PBR、LectureRoom 双灯训练的独立 C 灯评分。 |
| 四，固定灯况烘焙 | 已用 Livingroom 四个训练相机打乱顺序读回教师并实际更新四步。导出 201,000 个高斯，16 个非 radiance 字段逐字节一致。该次工程测试用 1 SPP。 | 两个锁定灯况的 64 SPP 试跑、全训练集教师、各 3,000 步烘焙、独立 GT 评分和单卡正式帧时。 |

## 第一阶段 A 的验收

新场景包含原生 Principled 金属和电介质、平滑高光非金属及两个独立发光体。三灯况共享几何和曝光。用独立改灯重渲染检查线性分光还原，并用首交点射线核对材质、深度和世界法线。开发样本的 23,444 条内部射线全部匹配。训练、开发、测试中金属像素分别占有效材质像素的约 12.25%、12.24%、12.22%，每个相机均含金属正例及电介质负例。400 个相机的分光渲染累计耗时 1,096.48 秒，单相机中位 2.83 秒。[数据收据](EAG-PT/_docs/metal-studio-release.json) · [十个开发视角预览](EAG-PT/_docs/metal-studio-development.png)

| 可复核输入 | SHA-256 |
|---|---|
| Blender 源场景 | `3ab264e7d0d0e5e4270e0d99dbc92305cb174a7a0a37a5df3459e6181058a53a` |
| 相机、灯况及切分清单 | `577e736551a1be4b4ee7699ae7af43920c10d22ba433e4a5195ff607b043c154` |
| 完整 EXR 哈希清单 | `f12fe0a64f4b6e3795376283f30636d610b08007b964f1a7034faa5a8df28971` |
| 仅用训练视角 RGBD 生成的 20 万点初始 PLY | `c183f5f20b6fbdbec742a2a6836305a60c051a4eabe152627e972b8fb2e13822` |

全量数据收据在 `metal-studio-v1/aov-audit.json`。训练帧 `0000-0001` 有 193,054 个有效材质像素，BaseColor、Roughness 的 AOV 梯度 L2 范数分别为 0.0007125 和 0.0006024。固定采样 RGB 测试中，PBR 的三项材质梯度均为有限非零值。Lambert 的 Roughness 和 Metallic 导数经有限差分验证为零。[GPU 预检收据](EAG-PT/_docs/metal-studio-preflight.json)

## 第二阶段的异常与重试

首份 Stage 0 在参数 30,000 对应的 30,001 次更新后生成了 PLY，开发集 sRGB PSNR 为 31.83 dB。逐步损失记录显示，训练相机 `0268-0001` 在第二次更新时发光掩码损失已经溢出。以原生 Emit 逐像素核对后，350 张派生掩码共发现 7,292,810 个像素不符。这次 PLY 及使用旧适配器的单步几何预检均被排除，失败尝试保存在 Linux 原始目录。

问题出在向 OpenImageIO 的单通道 EXR 写入器传入了二维数组。提交 `c65b2e7a8535f3374e448bee745e47f114a608d0` 改用明确的 H×W×1 输入并逐张读回，350 张均与原生 Emit 二值化结果逐像素相同。训练若再次出现非有限损失，会立即报告相机和迭代。几何深度评价统一投影到源数据的相机 Z 轴。新单步预检 PLY 的 SHA-256 为 `eb1bec1203116bee3607105a4d97a52f0800c0f037fae1c43692a90bdba7dbd8`，基于它的 RGB 双臂与原生材质梯度复核均通过。正式训练于 2026-11-30 11:14 从同一份训练点云独立重开。

## Kitchen 误差归因

八帧原光的去噪线性 MAE 在开启拟合的 Metallic 后增加 0.007485。开发训练相机预先选为 261、282、341、389，其中 261 和 282 用于 1024 SPP 与独立种子对照。在 64 SPP、使用数据集原光参考时，四帧的 ARM−AR 去噪 MAE 差值分别为 +0.09689、−0.02746、+0.00066、−0.00179。这个分布要求结合逐帧光传输和采样波动解释均值。[相机与种子协议](EAG-PT/_docs/hdr_protocol.json)

在已知光滑金属的正视白炉数值实验中，粗糙度 0.02 时旧 GGX 法线分布的积分约为 0.001792，候选稳定表达式约为 1。对应的金属反射率从约 0.001613 恢复到 0.90。候选默认关闭时，实测 noisy、denoised、direct、indirect、emission 和 shadow 与原始构建逐像素相同。[白炉积分记录](EAG-PT/_docs/hdr_ggx_audit.json) · [候选验证门槛](EAG-PT/_docs/hdr_candidate_protocol.json)

两个 1024 SPP 代表视角上的 ARM−AR 平均去噪线性 MAE 在两个独立 A8 种子下分别为 +0.035130、+0.035042。第 261 帧的原始误差增量约 +0.09809，其中直接光贡献 +0.10650，间接光贡献 −0.00841；第 282 帧改善。切换 Cycles 参考种子后，两帧的对应增量分别只变化约 0.0000352、0.00000086。

四个开发视角的原光去噪线性 MAE 分别为 AR 0.095458、原 ARM 0.112483、修复后 ARM 0.112475。单因素 GGX 修复只消除正向退化的 **0.04289%**，晋级要求为 50%。原光和改灯去噪 PSNR 相对原 ARM 的差值为 −0.00285、−0.01454 dB，两项均通过 −0.2 dB 保护线。按预注册规则停止该候选，不使用新相机追加筛选。后续采用 `selected_exact_ggx=false`，冻结 ARM PLY 的 SHA-256 为 `1d84d0b9528083b5a1548459b662f6433c8a5e5aa1561355ecf4caaf96403deb`。

## 后续结果位置

| 结果 | Linux 相对实验根目录的路径 |
|---|---|
| Kitchen 完整归因、候选与冻结决定 | `kitchen-hdr/hdr-attribution.json`、`kitchen-hdr/freeze.json` |
| 独立材质训练与正式留出 | `metal-studio-fit-v1/metal30/receipt.json`、`metal-studio-fit-v1/score64/summary.json`、`metal-studio-fit-v1/score1024/summary.json` |
| 公开基准的逐帧结果与五景汇总 | `benchmark-*/`、`cross-scene/five-scene.json` |
| 两个固定灯况的单独结果 | 对应 `baking-*/result.json`；两项完成后记录于 `completed.json` |
