# EAG-PT PBR 后续四阶段实验记录

**截至 2026-11-30 21:34（北京时间）归档，Metal Studio 的有监督材质恢复和 64 SPP 三灯留出评估已通过。** 高采样复核尚余 11 个模型与灯况组合。五场景比较已有拟合结果，正式烘焙和帧时测量尚未启动。[后续路线、恢复顺序与验收条件](EAG-PT-PBR_后续实验路线.md)

本轮从 `b4663cbfdd7f85d4e631e17798bdb48491370039` 的 Kitchen 和 Livingroom 结果出发。断电前归档的功能分支为 `feature/pbr-kitchen-render-loss`，代码提交为 `507e5546d0c1fc79b7030cebacbc2d4e7baf651a`。实验使用 RTX 4090，以下 Linux 产物均以源码运行目录 `EAG-PT/` 下的 `_output/roadmap-v1/` 为根。AR 表示拟合 BaseColor 和 Roughness，ARM 进一步拟合 Metallic，B0 为官方漫反射基线。

| 阶段 | 已验证 | 完成该阶段还需取得的证据 |
|---|---|---|
| 一 A，独立金属场景 | Metal Studio 完整发布。400 个相机共享三灯位姿，320/30/50 个训练、开发、测试身份互斥。4,404 份 EXR 已全部解码。 | 已通过数据门。 |
| 一 B，Kitchen 原光 HDR | 八帧复算、四个开发视角、两个 1024 SPP 代表视角的双种子、Cycles 参考和单因素修复筛选均已完成。 | 已发布 `kitchen-hdr/freeze.json`，继续采用原 ARM 和原渲染器。 |
| 二，独立材质恢复 | 八组模型、三灯、50 个相机的 1,200 个 64 SPP 输出已正式评分，400 步监督 ARM 通过采纳门和独立改灯比较。1024 SPP 已发布 13/24 个组合，即 26/48 个视角输出。 | 其余 22 个高采样输出、完整高采样评分和 L0 单反弹缓存消融。 |
| 三，五场景 | Kitchen 三组拟合已锁版，LectureRoom 已完成 Stage 0 和 B 灯校准。Livingroom 和 LectureRoom 分别停在官方 B0 拟合。FR 两景完成源数据核验。 | 合成双灯比较、实拍原光比较、LectureRoom 独立 C 灯评分以及五景汇总。 |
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

重跑覆盖 320 个训练相机，30,001 次更新的损失均有限，首末值为 0.322305 和 0.009561。正式 Stage 0 PLY 的 SHA-256 为 `e4189dc3d606aa4b852532f3ef64a67b778fa6cf03a46e096b9fa687c75f016a`。30 个开发相机的 RGB 线性 MAE 为 0.010637，有效深度命中率为 99.9968%，相机 Z 深度 MAE 为 0.02316 米，法线平均夹角为 1.006°，发光体 IoU 为 0.99481。

监督 AR 拟合后，训练集 BaseColor、Roughness、Roughness 边界 MAE 为 0.002864、0.003580、0.056064。下表的差值均为训练误差相对 0.05 Metallic 初始化的绝对变化。

| Metallic 预算 | 类别平衡 MAE 变化 | 负类 MAE 变化 | 结论 |
|---|---:|---:|---|
| 30 步 | −0.404690 | −0.047100 | 训练集筛选通过。 |
| 从同一 AR 独立重开 400 步 | −0.497067 | −0.047872 | 正式 PLY 已发布，并通过下文的 50 视角材质及三灯留出评估。 |

400 步模型 SHA-256 为 `134292d4fd5bd7b2820e3f3f79ec1e5e61dbfe0ec95eca346bae3a8c929bc297`。各组相机序列、逐步损失和输入输出指纹保存在 Linux 实验根目录下的 `metal-studio-fit-v1/`。

八组模型在提交 `a1e0437756e9b55a51cc05b847ff0de32be74902` 锁版后首次评估 50 个保留视角。监督 ARM 的金属精确率为 0.99559，召回率为 0.99974，类别平衡 MAE 相对初始化下降 0.49714，负类 MAE 下降 0.04792。下表区分两种监督条件。[留出材质指标与模型指纹](EAG-PT/_docs/metal-studio-heldout-materials.json)

| 同一几何、相同 50 个视角 | BaseColor MAE | Roughness MAE | Metallic IoU |
|---|---:|---:|---:|
| 原生 AOV 分步拟合的 ARM | 0.002737 | 0.003478 | 0.99533 |
| 仅用原光 RGB 拟合的 PBR | 0.39986 | 0.29555 | 0.16323 |

监督 ARM 的 Roughness 边界 MAE 为 0.05610。两组对光滑边界和金属覆盖的恢复程度有明显差距。

### 三灯正式筛选结果

在固定 64 SPP、7 bounce、50 个相机的正式比较中，ARM 相对 AR 在 L0、L1、L2 的去噪 PSNR 分别提高 3.490、3.660、3.361 dB，全部超过 −0.2 dB 下限。独立 L2 的全图及真金属区域 MAE 同时优于同预算 Lambert，通过了预注册机制门。下表为 L2 去噪图，均值按相机配对，金属区域按有效像素加权。监督条件见各模型列名。

| L2 模型 | 全图线性 MAE | 真金属 MAE | sRGB PSNR（dB） | 光照变化量 MAE |
|---|---:|---:|---:|---:|
| 官方 diffuse B0 | 0.024771 | 0.052298 | 25.975 | 0.010513 |
| AOV 同预算 Lambert | 0.025976 | 0.073712 | 24.915 | 0.011293 |
| AOV 拟合 AR | 0.021864 | 0.072719 | 26.495 | 0.010157 |
| **AOV 拟合 ARM** | **0.016802** | **0.029122** | **29.856** | **0.007480** |
| 仅 RGB 同预算 Lambert | 0.129739 | 0.113063 | 13.630 | 0.036776 |
| 仅 RGB 同预算 PBR | 0.126180 | 0.090002 | 13.811 | 0.035573 |

监督 ARM 相对同预算 Lambert 的全图 MAE 差值为 −0.009174，95% 相机重采样区间为 [−0.010081, −0.008262]。真金属差值为 −0.044590，区间为 [−0.052781, −0.036111]。在同一份 ARM PLY 上只切换着色，PBR 相对 Lambert 的全图差值为 −0.008434。只用原光 RGB 训练时，全图差值为 −0.003559，区间为 [−0.004637, −0.002527]。这一结果的适用范围是该独立几何和预先冻结的 L2 灯况。五场景比较承担跨场景检验。

1,200 个输出的机器可读表为 `metal-studio-fit-v1/score64/summary.json`，SHA-256 为 `f878857b7cb62cab3f37a3628fa1c7e8f75f4d29b096c34d75d3181390e8ed5b`。根据该决定，第四阶段的两个固定灯况选为 Kitchen S100 与 Metal Studio L2。

L2 逐相机核对显示，相对同预算监督 Lambert，监督 ARM 在 50/50 个视角的全图和真金属区域上均降低了线性 MAE。全图按相机等权平均后下降 **35.3%**，金属区域按 1,142,089 个有效像素汇总后下降 **60.5%**，平均去噪 PSNR 提高 **4.941 dB**。仅用原光 RGB 训练的 PBR 在 L2 也有较小的改灯收益，但其 Metallic IoU 为 0.16323。后续用五场景检验 RGB 监督的改灯泛化。物理材质本身的精度仍需在具备材质真值的场景上衡量。

展示图使用预先选定的留出相机 `0105-0001` 和 `0304-0001`。两张图均来自正式 64 SPP 评分。可从 **Windows 工作区根目录** 找到以下文件。

| 本地文件 | 内容 |
|---|---|
| `PBR-roadmap-v1/figures/metal-studio-l2-relighting.png` | 同一相机下并排显示 Lambert、监督 PBR 和 Cycles 真值。统一的 sRGB 显示变换便于检查球体倒影和方块边缘高光。 |
| `PBR-roadmap-v1/figures/metal-studio-l2-heldout-metrics.png` | 50 个留出视角的全图及金属区域配对误差。 |
| `PBR-roadmap-v1/figures/metal-studio-l2-source/metrics.json` | 作图所用全部逐相机分数、两个展示相机的源图哈希及正式汇总指纹。 |

### 1024 SPP 复核的断点

相同的两个预定相机参加全部 24 个模型与灯况组合。归档收据记载 `ar`、`constant`、`lambert`、`b0` 已分别完成 L0、L1、L2，`arm` 已完成 L0。中断时正在渲染 `arm/L1`，该组合尚无完成收据。剩余组合为 `arm` 的 L1、L2，以及 `arm_lambert`、`rgb_arm`、`rgb_lambert` 各自的 L0、L1、L2。高采样正式汇总和原光缓存开关实验均待完成。[独立场景评估协议](EAG-PT/_docs/metal-studio-protocol.json) · [缓存消融协议](EAG-PT/_docs/metal-studio-cache-protocol.json)

## Kitchen 误差归因

八帧原光的去噪线性 MAE 在开启拟合的 Metallic 后增加 0.007485。开发训练相机预先选为 261、282、341、389，其中 261 和 282 用于 1024 SPP 与独立种子对照。在 64 SPP、使用数据集原光参考时，四帧的 ARM−AR 去噪 MAE 差值分别为 +0.09689、−0.02746、+0.00066、−0.00179。这个分布要求结合逐帧光传输和采样波动解释均值。[相机与种子协议](EAG-PT/_docs/hdr_protocol.json)

在已知光滑金属的正视白炉数值实验中，粗糙度 0.02 时旧 GGX 法线分布的积分约为 0.001792，候选稳定表达式约为 1。对应的金属反射率从约 0.001613 恢复到 0.90。候选默认关闭时，实测 noisy、denoised、direct、indirect、emission 和 shadow 与原始构建逐像素相同。[白炉积分记录](EAG-PT/_docs/hdr_ggx_audit.json) · [候选验证门槛](EAG-PT/_docs/hdr_candidate_protocol.json)

两个 1024 SPP 代表视角上的 ARM−AR 平均去噪线性 MAE 在两个独立 A8 种子下分别为 +0.035130、+0.035042。第 261 帧的原始误差增量约 +0.09809，其中直接光贡献 +0.10650，间接光贡献 −0.00841；第 282 帧改善。切换 Cycles 参考种子后，两帧的对应增量分别只变化约 0.0000352、0.00000086。

四个开发视角的原光去噪线性 MAE 分别为 AR 0.095458、原 ARM 0.112483、修复后 ARM 0.112475。单因素 GGX 修复只消除正向退化的 **0.04289%**，晋级要求为 50%。原光和改灯去噪 PSNR 相对原 ARM 的差值为 −0.00285、−0.01454 dB，两项均通过 −0.2 dB 保护线。按预注册规则停止该候选，不使用新相机追加筛选。后续采用 `selected_exact_ggx=false`，冻结 ARM PLY 的 SHA-256 为 `1d84d0b9528083b5a1548459b662f6433c8a5e5aa1561355ecf4caaf96403deb`。

## 第三阶段 · 五场景各自的恢复点

Metal Studio 提供有原生材质真值的独立验证。下表的五个基准场景另行统计。截止归档，五景的正式汇总尚未生成。

| 基准场景 | 已落盘 | 中断位置及尚缺的证据 |
|---|---|---|
| Kitchen | 官方 B0 完成 401 次更新，仅 RGB 的同预算 Lambert 与 PBR 各完成 800 步。三组拟合、已有 AOV 材质及原光／改灯模型已锁版。 | 复用模型进行 A、B 两灯的 64 SPP 留出渲染、1024 SPP 代表角复核和统一评分。B 对应 Kitchen S100。 |
| Livingroom | Stage 0、已有监督材质和 A、B 两灯的监督 PBR 模型已发布。B 对应 S110。 | B0 最后一条落盘进度为 `iter160`。该次拟合未写出可恢复的中途 PLY。重启后从原 Stage 0 重做 B0，再完成 RGB 两臂及原光／改灯比较。原生标签只覆盖部分可见材质，Metallic 全零。 |
| LectureRoom | 30,000 步 Stage 0、源数据审计、基于训练相机的 B 灯校准均已发布。A、B、C 灯按相机身份配准。 | B0 最后一条落盘进度为 `iter140`，同样须从已发布 Stage 0 重做当前 B0。随后完成 A 单灯与 AB 双灯的 RGB Lambert/PBR 拟合，独立 C 灯用于留出评分。 |
| Classroom（FR） | 原光输入与相机划分已通过源数据审计。 | 正式训练尚未启动。该数据仅支持原光新视角比较，缺少配对改灯 GT 和材质 AOV。 |
| Conference（FR） | 原光输入与相机划分已通过源数据审计。 | 正式训练尚未启动。与 Classroom 一样，仅按具备 GT 的项目评分。 |

上述两条 `iter` 值是中断日志的最后可见记录。两次中断的官方 B0 都没有保存对应的 Adam 状态。已发布阶段、日志和未完成的尝试目录均在存档内。[合成场景驱动](EAG-PT/_scripts/run_synthetic_transfer.py) · [实拍场景驱动](EAG-PT/_scripts/run_real_scene_transfer.py)

## 第四阶段 · 正式烘焙前的证据

Livingroom 四视角测试已经验证相机名与教师图的对应关系、radiance 更新和其余字段的冻结。Kitchen S100 与 Metal Studio L2 的全训练集教师、每景 3,000 步烘焙和独立 GT 评分尚未产生。当前没有正式实测 FPS，实时画质和时延结论应等待这两个固定灯况的测量。[烘焙与计时协议](EAG-PT/_docs/roadmap-baking-protocol.json)

## 存档与结果索引

2026-11-30 21:02 挂起四个实验进程组，共 11 个进程。21:34 完成两块物理 NVMe 的独立归档和刷盘。39,771 个普通文件（39,135,560,600 字节）在工作盘和备份盘上逐一通过 SHA-256 比对，188 个软链接均核对，未发现悬空目标。归档包括工作树、Git 分支完整历史、合成与实拍输入、目录外起始模型、已完成与中断的尝试。Windows 工作区的 `PBR-roadmap-v1/power-archive-20261130/VERIFIED.json` 保存收据，`PBR-roadmap-v1/power-archive-20261130/RECOVERY.md` 保存实际归档位置和还原方法。

| 状态 | 证据 | Linux 相对实验根目录的路径 |
|---|---|---|
| 已归档 | Kitchen 误差归因与冻结决定 | `kitchen-hdr/hdr-attribution.json`、`kitchen-hdr/freeze.json` |
| 已归档 | Metal Studio 数据发布、模型锁定、材质留出结果 | `metal-studio-v1/aov-audit.json`、`metal-studio-fit-v1/frozen/lock.json`、`metal-studio-fit-v1/test-material/results.json` |
| 已归档 | 三灯 64 SPP 正式评分、13 个 1024 SPP 组合的完成收据 | `metal-studio-fit-v1/score64/summary.json`、`metal-studio-fit-v1/spp1024/<模型>/<灯况>/receipt.json` |
| 已归档 | Kitchen 锁定模型、LectureRoom Stage 0 与 B 灯校准、三个实拍场景源数据审计 | `benchmark-kitchen/model-lock.json`、`benchmark-lectureroom/stage0/iter30000-plys/optimized-2d-gaussians.ply`、`benchmark-lectureroom/B-calibration/receipt.json`、`real-source-audit/` |
| 待生成 | 1024 SPP 完整汇总、L0 单反弹缓存消融 | `metal-studio-fit-v1/score1024/summary.json`、`metal-studio-fit-v1/l0-cache/summary.json` |
| 待生成 | 五场景逐景评分与汇总 | 合成场景 `benchmark-<场景>/scores/results.json`，实拍场景 `benchmark-<场景>/<训练灯况>/scores/results.json`，最后为 `cross-scene/five-scene.json` |
| 待生成 | 两个固定灯况的烘焙结果与总收据 | `baking-kitchen/result.json`、`baking-metal-studio/result.json`、`completed.json` |
