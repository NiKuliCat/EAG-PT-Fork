# EAG-PT PBR 后续实验路线

**2026-12-03 第三轮独立验收已完成。** Kitchen 新候选在 41/50 个新视角提高 PSNR，距画质线仍差 1.91 dB；Metal Studio 原烘焙距画质线差 1.65 dB。两景端到端帧时通过。[本轮指标、对照与后续实验](#第三轮独立验收与后续顺序)

**2026-12-03 更新｜新 50 角烘焙验收完成。** Kitchen 降低学习率后，独立 GT PSNR 较原烘焙提高 6.85 dB，距画质门槛仍差 2.40 dB。Metal Studio 的低学习率臂达到两条整图数值门槛，开发集方块高光退化，正式选型保留原烘焙。详见[第四阶段续验](#第四阶段续验--烘焙画质)。

**2026-11-30 断电归档交接。下一次获准恢复实验后，先接续 Metal Studio 的 1024 SPP 双视角复核，再完成五场景的 RGB 同预算对照，最后验收 Kitchen S100 与 Metal Studio L2 的固定灯况烘焙。** 第一阶段已结束。第二阶段的材质与 64 SPP 三灯评估已通过。第三阶段已开始。第四阶段只完成了四步工程测试。

路线起点为 `b4663cbfdd7f85d4e631e17798bdb48491370039`，分支为 `feature/pbr-kitchen-render-loss`。归档时的运行代码为 `507e5546d0c1fc79b7030cebacbc2d4e7baf651a`。下文“阶段一至四”指本路线的四项实验。Stage 0 指辐射与几何重建，AR 指 BaseColor 和 Roughness，ARM 再包含 Metallic。逐项数值、失败尝试和断电恢复点见[四阶段实验记录](EAG-PT-PBR_后续四阶段实验记录.md)。历史 Kitchen 验收和项目的原始目标分别见 [Kitchen 验收记录](EAG-PT-PBR_Kitchen四阶段验收.md)和[研究目标与实验矩阵](EAG-PT_实现框架与Baseline改进分析.md)。

## 新会话从这里接手

| 读取顺序 | 位置 | 要核对的问题 |
|---|---|---|
| 1 | Windows 工作区根目录下的 `Kitchen-render-loss/`，即本分支的独立工作树 | 在这里改代码和文档。相邻的 `EAG-PT-Fork/` 保留原开发现场。 |
| 2 | Windows 工作区根目录下的 `PBR-roadmap-v1/power-archive-20261130/RECOVERY.md` 和 `VERIFIED.json` | 恢复说明给出两块物理盘的位置和完整校验方法。2026-11-30 21:34 北京时间的收据覆盖 39,771 个普通文件和 188 个软链接。 |
| 3 | Linux 功能工作树的 `EAG-PT/_output/roadmap-v1/` | 这是原运行根目录。核对 `metal-studio-fit-v1/frozen/lock.json`、`metal-studio-fit-v1/score64/summary.json`、`kitchen-hdr/freeze.json` 及各场景已发布收据。 |
| 4 | 本文末尾的“恢复运行与最终交付” | 按开机状态核验进程、选择恢复入口。正式运行沿用原目录，由驱动为中断的步骤建立新 attempt。 |

当前最强的证据来自**有原生材质真值监督**的 Metal Studio。在 50 个留出视角下，独立改灯 L2 的全图线性 MAE 相对同预算 Lambert 下降 35.3%，金属区下降 60.5%。只用原光 RGB 拟合时，同一场景的 Metallic IoU 为 0.16323。下一轮需要分别回答高采样是否复现改灯收益、RGB 输入能否跨场景泛化，以及烘焙后能否同时达到画质与帧时目标。[留出材质指标](EAG-PT/_docs/metal-studio-heldout-materials.json) · [独立场景协议](EAG-PT/_docs/metal-studio-protocol.json)

## 制定路线时已有的证据

| 已有证据 | 后续实验怎样使用 |
| --- | --- |
| Kitchen 的 20 万点 Stage 1 模型在 50 个留出相机上，BaseColor MAE 为 0.00596，Roughness MAE 为 0.00231，边界 MAE 为 0.03928。独立 400 步 ARM 模型的金属 IoU 为 0.866、召回率为 0.958，18 个非 Metallic 字段逐字节一致。 | AR 与 ARM 构成只改变 Metallic 的配对模型。后续定位原光误差可直接复用它们。 |
| 同一八帧上，ARM 原光去噪 PSNR 提高 0.117 dB，线性 HDR MAE 却从 0.07669 升至 0.08418。改灯后，真金属区域的线性 MAE 从 0.02870 降到 0.01369。 | 同时观察 HDR 能量、显示域质量和材质误差。为原光与改灯分别作出判断。 |
| 原光单反弹线性 MAE 相对 AOV 对照，单独校正入射光降低 5.557%，联合更新并启用校正降低 5.633%，联合更新后关闭校正降低 0.083%。Kitchen 窗裁剪使第一灯位 50 帧去噪 PSNR 提高 1.70 dB，但光照变化量 MAE 从 0.04056 升至 0.04108。 | 原光缓存校正、物理材质、窗口几何编辑分别设开关。单反弹增益仅应用在对应估计器。跨场景主实验关闭 Kitchen 专用窗裁剪。 |
| Livingroom 的 8 个留出相机上，原生 Principled 标签覆盖可见非发光像素的 29.23%，BaseColor/Roughness MAE 为 0.00903/0.01366。这些标签的 Metallic 全为零。 | 保留为独立的 BaseColor/Roughness 和改灯样例。非零金属恢复另设独立场景检验。 |

Linux 运行目录按仓库内 `EAG-PT/` 计。冻结的 AR 输入是 `_output/kitchen-cache-750f68b-400/render/optimized-2d-gaussians_pbr_ar.ply`，SHA-256 为 `e57b23fc4cabef5d3c9216d1d9991e901b53ece00e3df58f652763991f00cc17`。ARM 输入是 `_output/kitchen-metallic-v1-400/metallic.ply`，SHA-256 为 `1d84d0b9528083b5a1548459b662f6433c8a5e5aa1561355ecf4caaf96403deb`。[缓存消融](EAG-PT-PBR_Kitchen二轮验证.md) · [Metallic 与高亮区域结果](EAG-PT/_docs/kitchen-stage2-metallic-results.md) · [Livingroom 结果](EAG-PT/_docs/livingroom-stage1-a8-results.json)

## 当前优先级与完成条件

| 优先级 | 从哪里接续 | 要交付的结果 | 如何判定 |
| --- | --- | --- | --- |
| 已冻结 · 第一阶段 | 复用已发布的 Metal Studio 数据集和 Kitchen 传输决定 | 原生材质、三灯相机清单及 `freeze.json` | GGX 候选只消除了正向退化的 0.04289%，门槛为 50%。后续沿用原 ARM 和原 BRDF。 |
| 先补齐 · 第二阶段 | 从 ARM/L1 开始完成剩余 11 个 1024 SPP 组合。沿用预先指定的 `0105-0001`、`0304-0001` | 24 个模型与灯况组合、48 个高采样输出、`score1024/summary.json`。随后做 L0 单反弹缓存开关对照并生成独立场景报告 | 高采样与 64 SPP 使用同一模型锁。逐视角报告增益方向和幅度。将两个相机分别与自身的 64 SPP 结果配对，若增益反向，记录差异并检查参考、采样和去噪。50 视角主结果保留原口径。 |
| 已具备启动条件 · 第三阶段 | 复用 Kitchen 已锁定的拟合结果。断电后 Livingroom、LectureRoom 各从自己的 Stage 0 新开 B0，再接 FR 两景 | 各场景逐视角配对指标、五景汇总、LectureRoom 的单灯与双灯训练对独立 C 灯的比较 | 跨场景改灯主判断使用 RGB 同预算分支。Kitchen B、Livingroom B、LectureRoom C 中至少两个独立几何的 64 SPP 去噪线性 MAE 下降，才支持跨几何的方向一致性，同时报告退化场景与置信区间。 |
| 最后验收 · 第四阶段 | 两个灯况已确定。等五个场景评分和第二阶段两档采样报告齐全 | 每个灯况各一份 3,000 步烘焙模型、独立 GT 画质、教师成本及 RTX 4090 实测帧时 | 两个灯况分别判断。540 × 360 下端到端 p95 ≤ 33.3 ms，且相对离线教师的对 GT 平均 PSNR 差 ≥ −1.0 dB。 |

下列第一、二阶段的方法说明保留最初的设计依据。已执行的切分、预算和门槛以锁版协议及收据为准。后续新增候选应在训练或开发集提出假设，使用新的独立验证设计，保留这批已查看的测试结果。[独立场景协议](EAG-PT/_docs/metal-studio-protocol.json) · [实拍协议](EAG-PT/_docs/roadmap-real-splits/protocol.json) · [烘焙协议](EAG-PT/_docs/roadmap-baking-protocol.json)

## 第一阶段 A · 建立独立金属场景

1. **先审资产，再决定制作。** 现有 Blender 归档提供 Kitchen、Livingroom 及其改灯版本。FR 与 LectureRoom 归档未提供所需的逐像素原生 Metallic 真值。先核验候选场景的几何来源、材质节点和再分发条件。如无合格输入，使用本地 Blender/Cycles 脚本制作独立几何场景。主体至少包含粗糙与光滑金属、颜色相近的电介质、容易出现强高光的非金属表面，以及可分离的发光体。让同一材质在多个相机、入射角和亮度下可见。
2. **在看预测前锁定三种光照。** L0 为原光。L1、L2 使用明确记录的灯位或强度变化。所有灯况共享相机、几何、材质、曝光、世界背景和色彩变换。L2 留作独立改灯测试。若后面试验多光照训练，只开放训练相机的 L0/L1。记录源场景与贴图指纹、灯参数、相机内外参、单位、分辨率、采样数、反弹数及种子。
3. **先发布小样，再渲染全套。** 从预定开发切分先选 8–12 个相机导出线性浮点 RGB、BaseColor、Roughness、Metallic、Depth、Normal、Emission 和材质有效掩码。逐文件解码。检查坐标与深度约定、通道范围、曝光和相机配准。在金属、高光非金属、遮挡边缘各抽取射线，与源材质插槽及首个可见表面对照。合法的黑色或零粗糙度材质由显式有效掩码识别。不支持的着色器单列覆盖率。
4. **按相机划分并封存。** 建议沿用 540 × 360，共 400 个相机，320 个训练、30 个开发、50 个最终测试。先分配相机身份，再挂接三种光照。一个相机在全部灯况中属于同一切分。在几何与源标签上按金属覆盖、低粗糙度高亮和普通表面的可见性分层，列出各层相机数、正负像素数和占比。仅在训练与开发切分看预览和调参，最终测试相机与 L2 均保留到版本锁定。

**进入训练的条件**是相机能一一配对、AOV 与源材质抽查一致、训练和测试都有来自多个视角的可见金属正例与电介质负例，且各项主指标的分母非零。交付源场景、导出脚本、相机与灯况清单、数据哈希、覆盖表、抽查图。若正例只出现在单个角度，先调整相机或场景覆盖，再发布训练集。[现有 Blender 配对导出实现](EAG-PT/_scripts/render_kitchen_source_pair.py) · [原生插槽导出与有效掩码示例](EAG-PT/_scripts/render_livingroom_principled.py)

## 第一阶段 B · 定位 Kitchen 原光 HDR 退化

**要解释的量是八帧去噪线性 MAE 增量 +0.007485。** 已有互斥分组中，发光表面贡献 −0.000302，真金属贡献 +0.000963，其余像素贡献 +0.006824。另一个有重叠的低粗糙度高亮组占净增量的 29.2%。因此，检查范围既包括金属高光，也包括被其照亮或反射到的其他表面。[既有八帧互斥分解](EAG-PT/_docs/kitchen-stage2-metallic-results.md)

| 步骤 | 具体实验 | 判断依据 |
| --- | --- | --- |
| 复算旧结果 | 从已有 S0/S100 的 AR、ARM EXR 重算八帧 noisy、denoised 和互斥区域加权 MAE。核验各项贡献之和。把这些已查看的相机作为诊断集。 | 复算与既有收据在记录精度内一致，才解释差异。 |
| 分离采样与传输 | 在训练或开发相机上预选 4 个代表视角，覆盖金属、低粗糙度亮面、漫反射和可见光源。先用相同种子对 AR/ARM、原光/改灯做 64 SPP 配对。选两个预定代表角升至 1024 SPP，再换独立种子估计噪声。 | 分别报告高采样前后误差符号、幅值和种子间波动。用 noisy 线性缓冲检查总辐亮度与 emission、direct、indirect 之和。 |
| 对齐参考 | 从同一源场景补 Cycles 高采样参考与分量。记录 A8 的 7 次反弹与原有 Cycles 参考的反弹上限。用匹配上限的参考做一次对照。核对直接/间接与颜色加权的分量定义。 | 按区域列出 A8 与参考的有符号辐亮度差、线性 MAE、主要差异分量。绝对误差及去噪图均单独评分。 |
| 只改一个因素 | 直接镜面项偏差稳定时，先在固定光源与已知材质上核对 GGX/Disney 的粗糙度映射、Fresnel、采样 PDF 与能量。间接项偏差稳定时，用 1/2/7 bounce 对照检查路径分类、可见性或能量累积。差异随种子或去噪器显著变化时，先做采样/去噪对照。 | 每个候选只更改一项，保留现有 ARM 为基线，生成可复现的逐帧误差图和失败样例。 |

建议的修复筛选标准是，在开发相机上消除至少一半相对 AR 的**正向** HDR MAE 增量，同时两灯况去噪 PSNR 相对现有 ARM 各下降不超过 0.2 dB。若开发集未复现正向增量，或者增量小于参考/种子波动，则报告可测的误差范围，保留现有 ARM。任何会更新材质的候选还需重评类别平衡 MAE、IoU 及冻结字段。仅改变渲染器的候选应保持输入 PLY 哈希一致。用全新预留相机或新灯位确认一次后，再决定是否替换基线。[Cycles 传输分量入口](EAG-PT/_scripts/measure_kitchen_cycles_transport.py) · [A8 渲染入口](EAG-PT/_scripts/pbr-p4-validation.sh)

## 第二阶段 · 独立材质恢复与公平对照

在新场景独立重建 Stage 0。先检查新视角 RGB、深度、法线和发光掩码。锁定同一几何与发光输入。对 PBR 分支先拟合 BaseColor/Roughness，再冻结这两项拟合 Metallic。可沿用 Kitchen 起步预算，AR 为 400 步，Metallic 为从同一 AR 起点独立重开的 30 步筛选和 400 步正式运行。记录初始化、Adam、学习率、分层相机序列与投影范围。历史默认值写入首轮配置，改动只用训练/开发数据选择。

| 对照 | 改变什么 | 要回答的问题 |
| --- | --- | --- |
| 官方 diffuse 复现 | 同一数据与编辑，保留官方 diffuse 材质恢复配置（256 SPP、400 步）及 7 bounce、1024 SPP 离线评估 | 作为完整方法，新系统相对官方起点的收益和成本是多少？ |
| 同预算 Lambert | 用相同几何、灯、曝光、相机、去噪器、采样预算和可用训练信息，与 PBR 走同一个评估器。另在同一已拟合 ARM 上只切换 Lambert 着色，隔离前向 BRDF 的作用。在 64 SPP 全量和预定 1024 SPP 代表角成对比较 | 在控制监督与采样后，引入微表面 BRDF 是否仍有收益？ |
| PBR 分步消融 | 固定同一几何、BaseColor 和灯源，先用训练侧确定的常数 Roughness、零 Metallic 作对照，再换成 AR 的拟合 Roughness，最后换成 ARM 的拟合 Metallic。原光入射缓存 on/off 仅在单反弹实验中成对测试 | 分开量化 Roughness、Metallic 和缓存校正的贡献。 |
| 监督与参考 | 区分原生 AOV 辅助训练和仅使用官方可得输入的训练。源材质渲染可作为参考上限 | 明确结论适用的监督强度，给材质恢复和渲染传播误差分别设参照。 |

每个有材质 GT 的场景报告 BaseColor、Roughness 整体/边界/内部 MAE，Metallic 正负类 MAE、平衡 MAE、精确率、召回率、IoU 和覆盖率。所有有配准 RGB 的灯况统一报告线性 HDR MAE、noisy/denoised sRGB PSNR、LPIPS、HDR-FLIP，以及 `(改灯预测−原光预测)−(改灯GT−原光GT)` 的线性 MAE。两组都有各自的原光预测。记录每相机配对差、最差视角和按相机重采样的不确定区间。同时给出按有效像素汇总的材质误差。

**先决定是否采纳模型，再决定是否主张优于 diffuse。** 30 步相对 0.05 初始化须使训练集类别平衡 MAE 下降，且负类 MAE 的绝对增幅不超过 0.05，才从同一 AR 独立重开 400 步。锁版后的 50 帧上按相同材质规则、非零召回及每灯况相对 AR 的 −0.2 dB 下限判定材质采纳。另外，为机制比较预注册以独立改灯 L2 的全图线性 MAE 为主指标，以真金属区域 MAE 为验证指标。两者相对同预算 Lambert 均改善，且原光 HDR 与感知指标的代价可量化，才推进“材质模型带来改灯收益”的主张。若优势只见于 AOV 辅助分支，保留为有监督结论。优势不稳定则给出负结果，返回传输或数据归因，暂缓扩大参数搜索。[既有金属筛选协议](EAG-PT/_docs/kitchen-stage2-metallic-protocol.json)

## 第三阶段 · 五场景与多光照验证

新建金属场景作为额外的有真值受控实验。原路线的五个基准场景分别承担以下任务。

| 场景及已冻结的 train/dev/test 相机数 | 可以检验的内容 | 下一步 |
| --- | --- | --- |
| Kitchen · 342/8/50 | 原光 A 与改灯 B（S100），已有配准参考、材质和几何 | 三组拟合已锁定。完成 B0、RGB 同预算与独立 AOV 对照的 64/1024 SPP 渲染、评分。主实验关闭专用窗裁剪。 |
| Livingroom · 342/8/50 | A 与 B（S110）有配准参考。原生材质标签只在部分区域有效 | 从原 Stage 0 重开 B0，再补 RGB 两组和 A/B 评估。仅在有效区域报告 BaseColor/Roughness。旧结果中的 8.16→30.31 dB 比较了是否执行光源编辑。 |
| LectureRoom · 74/12/13 | 三灯各有 99 个相机。原光 A、B-front（301）、C-back（302）共享相机身份 | 复用已完成的 Stage 0 与 B 灯训练侧校准，重开官方 B0。固定总步数，比较 A 单灯和 A+B 双灯共享材质对 C 的泛化。C 使用规定的单位增益，RGB 只在评分时读取。 |
| Classroom · 208/35/35，Conference · 142/24/24 | FR 已通过源数据校验，两景分别有 278、190 个原光相机 | 各跑独立 Stage 0、B0、RGB 同预算两组和原光留出评分。材质真值和配准改灯 GT 两栏填“无 GT”。 |

先在五场景填齐“官方 B0／同预算 Lambert／锁定 PBR”三列，按场景分别给原光、改灯和耗时。进入多光照训练时共享几何与材质，仅用训练相机估计各训练灯况的光源参数。第三灯使用预先给定、可复核的编辑条件，另报其来源。保留原设计的 A2 发光正则、A3 几何正则、A4 多光照共享材质为后续消融，分别在发光掩码、几何或跨灯一致性被诊断为主要误差时启动。一次只加入一个因素，胜出的设置再跨场景复测。高采样成本用固定代表角抽查，64 SPP 与 1024 SPP 的表格独立列示。

**完成标志**为每一项概括性结论都能回指具体场景、相机、监督条件和对照组。要主张跨场景改灯收益，至少应在两个独立几何、具有配准改灯 GT 的场景上看到方向一致的同预算改善，并公开其余场景的退化与缺失项。不同场景先逐场景比较，再汇总场景均值。有监督材质精度只在原生可验证区域统计。[五场景研究矩阵](EAG-PT_实现框架与Baseline改进分析.md)

## 第四阶段 · 光照烘焙与实时验收

1. **复用已验证的教师读取入口。** Livingroom 已完成 1 SPP、四个训练相机打乱顺序的四步冒烟测试。正式入口按相机身份读取该灯况的教师 EXR。Kitchen S100 与 Metal Studio L2 各自从四个训练相机的 64 SPP 试跑开始，核对相机、教师和编辑 PLY 的指纹。[正式驱动](EAG-PT/_scripts/run_roadmap_baking.py)
2. **按已锁定的灯况生成教师。** Kitchen S100 使用通用材质与物理灯球，关闭窗裁剪。Metal Studio L2 使用监督 ARM 的冻结 PLY。训练相机各自生成 64 SPP、7 次反弹的去噪线性教师。留出相机与两个 1024 SPP 代表视角单独生成评估图，分别与离线教师和同灯况 GT 对齐。
3. **训练并核验。** 以对应灯况的编辑后模型起步，3000 步仅拟合 radiance。重载 PLY 核查几何、透明度、发光和材质。对同一批留出相机分别比较“烘焙预测对教师”和“烘焙预测、离线教师各自对独立 GT”，保留高光、阴影和灯边缘的失败图。把固定灯况模型、准备教师的 GPU 时间、烘焙时间和模型体积一并交付。
4. **测真正的帧时。** 在同一 RTX 4090、同分辨率上预热，使用 CUDA 同步计时，多次遍历留出相机。单列纯渲染和端到端帧时、p50/p95、FPS 与显存。将图像保存与统计指标的时间另计。协议将首个交付目标定为 **540 × 360 下 p95 ≤ 33.3 ms**，同时在同一独立 GT 上，烘焙图的平均 PSNR 较去噪离线教师下降不超过 1 dB，另报线性 HDR 和 LPIPS。若速度达标但高光明显恶化，交付离线版本并记录烘焙质量差距。对固定灯况测得的帧率单独标注。

正式的教师、拟合与计时由[烘焙实现](EAG-PT/_scripts/roadmap_bake.py)和[烘焙协议](EAG-PT/_docs/roadmap-baking-protocol.json)定义。逐场景查看 `result.json` 的 `quality_passed` 和 `timing_passed`。五场景的方向门用于判断跨场景主张，双灯况可以各自给出烘焙工程结果。

## 恢复运行与最终交付

### 第一次连接时只读核验

归档记录的是 2026-11-30 21:02 挂起时的状态。新会话先按 Windows 工作区的 `EAG-PT-Linux_远程连接说明.md` 连接，在功能工作树的 `EAG-PT/` 子目录运行以下命令。把启动标识与备份内 `paused-processes.json` 的 `boot_id` 对照。若仍是同次开机且原队列仍在，先核对原进程组及其启动时间，只选择一种恢复方式。若已重启，原 PID 已过期，从磁盘收据接续。之后各代码块的 shell 变量沿用同一终端。

```bash
git branch --show-current
git rev-parse HEAD
git status --short
cat /proc/sys/kernel/random/boot_id
R="$(realpath _output/roadmap-v1)"
STUDIO="$R/metal-studio-fit-v1"
DECISION="$STUDIO/score64/summary.json"
TRANSPORT="$R/kitchen-hdr/freeze.json"
findmnt -T "$R"
sha256sum "$DECISION" "$STUDIO/metal400/model.ply"
find -L "$STUDIO/spp1024" -mindepth 3 -maxdepth 3 -name receipt.json | wc -l
```

归档时上面两份文件的 SHA-256 依次为 `f878857b7cb62cab3f37a3628fa1c7e8f75f4d29b096c34d75d3181390e8ed5b` 和 `134292d4fd5bd7b2820e3f3f79ec1e5e61dbfe0ec95eca346bae3a8c929bc297`，1024 SPP 完成收据共 13 份。若数量已有增长，先核对新增发布物再更新起点。若原盘缺文件，按本地 `RECOVERY.md` 找到独立磁盘副本并校验，保留原目录层级及软链接。恢复同一组实验时沿用既有身份文件、模型锁和目录名。代码改动仍在 Windows 检查并推送，Linux 使用 `git pull --ff-only origin feature/pbr-kitchen-render-loss` 后核对完整提交号。单纯更新文档不会改变历史实验的运行提交。

### 下一次明确继续实验后执行

以下为**重启后的顺序运行**示例。先激活 `EAG-PT` 环境和 CUDA 12.8，在 RTX 4090 检查驱动及已编译 tracer。归档中的 `paused-processes.json` 留有各队列原启动参数和所用路径。运行前确认没有另一个驱动写同一组输出，每次以新日志记录退出码。

```bash
source ~/anaconda3/etc/profile.d/conda.sh
conda activate EAG-PT
set -euo pipefail
export CUDA_HOME=/usr/local/cuda-12.8
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export EAG_PT_PATH_SEED=0
export PYTHONPATH="$R/tracer-matched:$PWD/_output/tracer-lib:$PWD"
nvidia-smi
python -c "import torch, eag_pt_tracer_optix; print(torch.cuda.get_device_name(0), torch.version.cuda, eag_pt_tracer_optix.__file__)"
```

**独立场景。** 先从原运行目录接续。驱动检查已发布步骤并跳过，未发布的步骤写入新的 `attempts/` 子目录。1024 SPP 补齐后，使用 12 个 L0 训练相机拟合入射光校正，在 50 个留出相机上用同一份 64 SPP 单反弹样本比较开关，分别报告线性 MAE 和 PQ L1。缓存实验只回答原光单反弹问题。[训练与评估驱动](EAG-PT/_scripts/run_metal_studio.py) · [缓存协议](EAG-PT/_docs/metal-studio-cache-protocol.json)

```bash
python -u -m _scripts.run_metal_studio --dataset "$R/metal-studio-v1" \
  --run "$STUDIO" --bundle "$R/official-b0" --transport-receipt "$TRANSPORT" --phase all
```

核对 `score1024/summary.json` 的模型锁、两个相机和 48 个输出，再核对 `l0-cache/{summary,fit,frames}.json`。首次出报告使用下列命令。完整报告已经存在时直接复用，报告目录只有部分文件时给本次报告指定新的目录名。验收文件是 `metal-studio-results.json`、`metal-studio-results.md` 和 `metal-studio-loss.png`。

```bash
python -u -m _scripts.report_metal_studio --run "$STUDIO" --output "$STUDIO/report"
```

**五场景。** 合成场景沿用阶段优先的原调度顺序。同预算 RGB 组共 800 步，分两个 400 步阶段，从同一几何和相机序列起步。两次中断的 B0 均须从各自的 Stage 0 重新执行设置为 400 的官方训练循环（401 次更新）。归档日志的 iter160 和 iter140 分别属于 Livingroom 与 LectureRoom，只能定位中断进度。运行根与相机切分应和原收据一致。[合成驱动](EAG-PT/_scripts/run_synthetic_transfer.py) · [实拍队列](EAG-PT/_scripts/queue_real_scene_transfer.py)

```bash
export PYTHONPATH="$R/tracer-matched:$PWD"
for phase in fit render64 render1024 score; do
  for scene in kitchen livingroom; do
    python -u -m _scripts.run_synthetic_transfer --scene "$scene" \
      --run "$R/benchmark-$scene" --phase "$phase" \
      --stage2-decision "$DECISION" --transport-decision "$TRANSPORT"
  done
done
python -u -m _scripts.queue_real_scene_transfer --roadmap "$R" --stage2-run "$STUDIO"
```

正式合成结果在 `benchmark-{kitchen,livingroom}/scores/`。实拍三景分别在 `benchmark-<scene>/A/scores/`，LectureRoom 双灯训练另有 `benchmark-lectureroom/AB/scores/`。核对各目录中的 `results.json` 和 `per-view.json`，对齐相机、训练监督与灯况。第三阶段读取已发布的 64 SPP 决定即可接续，若需与第二阶段共用一张卡，可按显存与实际用时安排，保留各自独立的运行日志。

**汇总及烘焙。** 五景材料齐全，且独立场景 64/1024 SPP 评分使用同一把模型锁后，从同一运行目录执行以下命令。查看 `cross-scene/five-scene.json` 的 `two_geometry_direction_gate`、各场景差值及区间，再分别读取 `baking-kitchen/result.json` 和 `baking-metal-studio/result.json` 的画质与帧时判定。两个结果写出后驱动生成 `completed.json`，其中也可能包含未达标的测量。[汇总与烘焙驱动](EAG-PT/_scripts/finish_roadmap.py)

```bash
python -u -m _scripts.finish_roadmap --root "$R"
```

### 后续研发方向如何取舍

| 后续观察 | 研究方向与后续证据 |
|---|---|
| 有监督改灯收益在高采样下保持，但 RGB 材质精度仍低 | 优先从 LectureRoom 的 A 与 A+B 等预算对比判断第二种光照能否改善独立 C 灯。真实场景没有材质真值，参数精度的验证仍放在带原生 AOV 的受控场景。 |
| 配准改灯场景中，方向一致的几何少于两个 | 报告逐景结果和退化最大的配对相机，用开发数据检查配准、光源强度和直接／间接误差，再选一个因素做新对照。发光正则、几何正则和入射光缓存分别评估。 |
| 烘焙速度或画质未达标 | 若主要是帧时，分开看纯渲染和端到端 p50/p95。若主要是画质，对比教师、烘焙图与 GT 的高光和阴影。保留本次离线版本、实测差距和预注册门槛。 |

后续每次交接都在实验记录中写明运行提交、输入及模型哈希、完成收据、相机切分、逐帧分数、峰值显存、耗时与 Linux 输出目录。Git 保存配置和精简结论，训练机保存 PLY、EXR、完整日志及运行收据。

## 第四阶段续验 · 烘焙画质

基线运行提交为 `507e5546`。本轮复用两份编辑 PLY、两份 3,000 步 PLY 和 64 SPP 教师。Linux 新产物根目录为 `_output/roadmap-baking-v2/`。Windows 已用冻结源场景完成每景 50 个新相机的几何筛选和封存，未生成验收图。下一步在每景 16 个训练相机以及 Kitchen 8 个、Metal Studio 10 个开发相机上定位暗部和高光误差。

Linux 已快进到 `f8e3876d7f05189d99dd105ca4b6b3f5f4c30c01`，RTX 4090 已启动基线诊断，主日志为 `_output/roadmap-baking-v2/diagnostic-20261202-222552.log`。训练教师直接复用，开发教师按预注册清单补渲染。

基线诊断已完成，运行提交 `f8e3876`。Kitchen 原烘焙对教师的训练／开发 PSNR 为 26.29／23.11 dB，开发暗墙区域有 30.83% 的可见权重来自部分通道归零高斯。Metal Studio 的训练／开发方块亮度 p95 为 0.1132／0.0950，教师为 0.1911／0.2313，训练内已丢失高光。两景先比较 Adam 学习率 0.01 与 0.001，保留原 3,000 步、教师、相机次序和逐通道截断。完整基线在 `_output/roadmap-baking-v2/<场景>/baseline-{train,dev}/`。

单因素消融已完成。两景拟合使用 `f8e3876`，3,000 步相机顺序与原训练逐项相同，非 radiance 的 16 个 PLY 字段逐字节一致。按预注册双条件，Kitchen 锁定低学习率候选，Metal Studio 锁定原烘焙。模型锁由 `826813d` 写入 `_output/roadmap-baking-v2/<场景>/candidate-lock.json`。独立 50 视角的 Cycles GT 与 64 SPP 教师均已启动。

独立验收使用已封存的 50 个新位姿／景。Windows 已存完整 Cycles GT；因中继上传缓慢，Linux 评分使用同源同版 Cycles 回放，两景的历史相机配准误差分别为 0.00004618、0.00000376 线性 RGB MAE。独立 64 SPP 教师已齐备，计时提交为 `168c966`，两臂共享同一套 GT 和教师。

### 2026-12-03 独立验收结果

每景 50 个新位姿、540 × 360、RTX 4090。两景均以预先锁定的模型作正式判定。Kitchen 低学习率候选的教师对 GT／烘焙对 GT 为 34.60／31.20 dB，差 −3.40 dB，端到端 p95 为 27.16 ms，距画质线 2.40 dB。同批原烘焙为 24.35 dB，候选提高 6.85 dB，线性 HDR MAE 从 .01838 增至 .03580。Metal Studio 选定原烘焙，教师／烘焙为 29.72／27.05 dB，差 −2.67 dB，p95 为 32.95 ms，距画质线 1.67 dB。两景保留离线教师作为正式画质交付。

Metal Studio 的低学习率实验臂在新位姿上为 29.05 dB、相对教师 −0.67 dB、p95 32.89 ms，达到两条数值门槛。其开发集方块高光局部 MAE 从 .24326 升至 .25739，正式选型已锁定原烘焙。后续验证该候选或视向表达改进时须另设独立位姿。Kitchen 下一步按教师亮度和发光区域拆分训练／开发 HDR 残差，定位低学习率带来的亮部退化。

评分与总收据运行提交为 `168c966`，跨机参考复核为 `d02303c`。Linux 的 `_output/roadmap-baking-v2/completed.json` 和每景的 `fresh-{baseline,candidate}/` 保存完整判定、评分及原始帧时。Windows `PBR-baking-v2/acceptance/` 收录相应结果、核验文件与 `fresh-review.png`。同景插值位姿的结果用于评估固定灯况新视角能力。

Windows 已从四组原始帧时与逐相机分数独立复核门槛。Kitchen 低学习率在 38/50 个新角提高 PSNR，两个最大差距的新角仍有过亮窗框、桌面和局部顶面色斑。Metal Studio 低学习率在 50/50 个新角提高 PSNR，但两个最大差距的新角仍丢失方块顶面强高光。两份对照图与所有正式指标已回传。

## 第四阶段第三轮 · 固定灯况烘焙

本轮使用独立根目录 `_output/roadmap-baking-v3/`。源收据 v1、v2 的 SHA-256 分别为 `e2d3bf53d8ab07eac41bde949c28155ffa069937ada477444fd808e292a48179`、`a22f5b9c3bbd704795a2be351235b9819b113123aa9e8ac36a85129da75319c1`。2026-12-03 开跑前 Linux HEAD 为 `a3f6c1a`。两批已查看的验收视角只用于历史记录。

1. Kitchen 用原学习率和低学习率 PLY，在冻结的训练 16／开发 8 个视角与同一份 64 SPP 教师比较。原始发光面、墙面代理和其他像素与教师线性亮度区间交叉，边界为 .01、.1、1、4。记录各区像素数、绝对误差总量和有符号亮度偏差。开发候选须降低全图线性 MAE，暗角 MAE 至多上升 5%，sRGB PSNR 至多下降 0.2 dB。根据训练归因选择一个因素，固定 3,000 步、相机顺序和教师。
2. Metal Studio 固定合金块平顶 81 个内侧世界点。以材质和深度排除遮挡，在同一表面比较跨视向教师 RGB。先用训练视角做逐点常量／一阶方向最小二乘，开发视角验证。至少 20 个点满足配准且一阶平均开发 MAE 低于常量时，测试逐高斯一阶 RGB 的 3,000 步烘焙；否则记录该表达假设未获支持。训练视角 16、开发视角 10，使用原 64 SPP 教师。烘焙候选须比同学习率固定 RGB 对照降低开发高光 MAE 并提高全图 PSNR。
3. 开发选型后锁定模型与数据指纹。正式验收另取每景 50 个新位姿，按方位分层、源几何遮挡检查，避开原 400 个相机和第二轮 50 个位姿。使用配准 Cycles GT、64 SPP 离线教师、RTX 4090 的 540 × 360 端到端 p95。通过线仍为相对教师 GT PSNR 差 ≥ −1.0 dB 且 p95 ≤ 33.3 ms。跨场景重光照能力需要另行以冻结方法在新场景和新灯况验证。

### 训练／开发归因与单因素登记

归因提交 `1d635a9`，每景收据为 `_output/roadmap-baking-v3/<场景>/diagnosis/residuals.json`。Kitchen 全图线性 MAE，原／低学习率在训练集为 .01460／.02204，开发集为 .02354／.07391。低学习率开发误差的 43.9% 落在非原发光、非墙面且教师亮度 .1–1 的桶，该桶线性亮度平均高估 .2957；训练误差的 45.0% 落在同桶，高估 .1225。原始 PLY 共 201,000 个高斯，14,185 个初始最大 RGB 通道大于 1，最大值 97.24。登记唯一变更为按每个高斯的初始最大 RGB 乘 Adam 更新量，乘数取 `max(1, max RGB)`。与第二轮 .001 臂使用同教师、同零随机种子、同相机顺序和步数，推理表示保持固定 RGB。

Metal Studio 81 个预定平顶点中 32 个满足深度、材质和多视角条件。每个有效点平均 7.97 个训练观测、4.63 个开发观测，平均训练视向跨度 156.87°，教师亮度极差均值 1.3570。逐点训练最小二乘在开发集的 RGB MAE 为常量 .36236、一阶 .45920。一阶试验未过预注册门槛，本轮保留既有正式模型作为新位姿复验对象。新位姿采用种子 20261203、插值 .37，距离原相机、第二轮留出相机及同批已选相机至少 5 mm。

### 单因素结果与封存

提交 `7eebf7a` 完成四步冒烟和正式 3,000 步。逐步相机身份与 .001 对照相同，16 个非 radiance 字段逐字节一致。Kitchen 候选 PLY 为 `_output/roadmap-baking-v3/kitchen/fit/baked.ply`，SHA-256 为 `c15682b0250046effeb4f1b10302e4d36a01a06e3cf82ef9824be1aa2c67a702`。

| Kitchen 指标，均对 64 SPP 教师 | 训练固定步幅 | 训练按亮度缩放 | 开发固定步幅 | 开发按亮度缩放 |
|---|---:|---:|---:|---:|
| 线性 MAE | .022040 | .007792 | .073906 | .027994 |
| 暗角 MAE | .001886 | .001805 | .003421 | .002933 |
| PQ L1 | .007468 | .005744 | .019788 | .014146 |
| sRGB PSNR（dB） | 37.40 | 37.99 | 27.02 | 29.20 |

开发角 `0261-0001` 全图 MAE 从 .35885 降至 .13635，PSNR 从 10.68 提至 13.45 dB，暗角 MAE 从 .00241 增至 .00279。候选通过预注册的开发均值门槛；该窗边角仍是误差较大的个例。正式入选 Kitchen 缩放步幅烘焙、Metal Studio 原烘焙，锁文件为各景 `candidate-lock.json`。两景第三轮 50 个新位姿与上轮最近相机的距离中位数分别为 .327 m 和 .307 m；两景最小距离分别为 .0089 m、.0234 m。位姿 SHA-256 分别为 `a1582ce7dda972e64a2910d911cf528cd8d4d0920196b432a1967b2c9f571113`、`f18acfc3ea086000fcca0ee53110cb1b220d8ab117a0962b5aca5b4a1db7eb22`。已在新位姿启动同源 Cycles GT 和 64 SPP 教师渲染。

### 第三轮独立验收与后续顺序

2026-12-03 已完成每景 50 个封存新位姿的独立验收。每景两套参考均按相机配准。Cycles GT 使用已核验的原始场景与灯况，离线教师使用 64 SPP。训练、教师和计时运行于 `7eebf7a`，收据汇总于 `c24188a`。每个受测模型在 RTX 4090、540 × 360 下预热 5 帧，再按相机顺序重复 10 次，共 500 个端到端样本。三个测量进程采样峰值均为 1,880 MiB。表中差值为同相机烘焙对 GT 与教师对 GT 的平均 PSNR 之差，区间为按相机配对重采样 5,000 次的 95% 百分位区间。

| 场景／模型 | 教师对 GT（dB） | 烘焙对 GT（dB） | 差值（dB），95% 区间 | 对 GT 线性 MAE | 端到端 p95（ms） | 单视角画质过线 |
|---|---:|---:|---|---:|---:|---:|
| Kitchen 固定步幅 .001 对照 | 32.64 | 28.34 | −4.30 [−5.24, −3.39] | .10405 | 28.92 | 9/50 |
| Kitchen 按初始亮度缩放步幅，正式 | 32.64 | 29.73 | −2.91 [−3.60, −2.27] | .07818 | 29.01 | 11/50 |
| Metal Studio 原固定 RGB，正式 | 29.80 | 27.15 | −2.65 [−3.10, −2.26] | .01984 | 32.12 | 6/50 |

Kitchen 在 41/50 个新角提高 PSNR，配对平均提升 1.39 dB，距正式画质线 1.91 dB。最差两个视角 `0037-0045`、`0042-0045` 的教师差分别为 −10.72、−10.42 dB。窗沿和桌面仍过亮，盘面缺少随视角变化的反射。Metal Studio 距画质线 1.65 dB，`0024-0001`、`0023-0001` 的方块顶面高光仍明显偏弱，球体和墙面有彩带。两个正式模型通过帧时门槛，画质交付继续使用对应离线教师。

Linux 产物在 `_output/roadmap-baking-v3/`，`completed.json` SHA-256 为 `949d165a50b49cecf904f94d9a9366bc4374302c696369259f0561aada668f5f`。每景 `reference/`、`fresh64/`、`fresh-control/` 和 Kitchen 的 `fresh-candidate/` 保存真值、教师、预测、逐相机分数和原始帧时，`fresh-review.png` 保存最差两角的同位对照。Windows 的 `../PBR-baking-v3/` 已回传收据与 WebP 对照图。Windows 已核对回传包 SHA-256 `d1ada3ee20926549bc489a812ff558a1b519e78a1624ad2c9766277da8d866a0`，重算所有配对 PSNR 差和 p95；v1、v2 总收据指纹与开跑前一致。

下一轮按以下顺序判断。两景本轮各 50 个验收视角归入历史回归集。

1. Kitchen 在既有训练教师上统计高辐射高斯的可见相机数和 3,000 步中的有效更新次数，并在原开发角 `0261-0001` 定量分开窗沿、桌面和暗角。若窗边误差集中在低覆盖高斯，单独改变训练相机采样权重；对照固定为本轮按亮度缩放的模型，继续使用相同预算和三项开发门槛。
2. Metal Studio 的 32 个有效点中，只有 5 个在开发视向上一阶优于常量。下一个低成本检验固定 L2 灯位、表面法线及源材质粗糙度，比较常量 RGB 与增加一个基于反射方向的镜面响应项。先用训练教师拟合，在此前未用的开发相机检验高光；若担心极值来自采样噪声，在同相机配对 64／1024 SPP 后再定。通过开发门槛后才投入整景训练。
3. 若要判定稳定跨场景重光照，冻结通过门槛的流程，在新几何与新灯况上逐场景报告配准 GT 画质和端到端帧时。第三轮测量的范围是 Kitchen S100、Metal Studio L2 的同景新位姿。

## 论文实验 · 原数据重光照的质量与耗时

2026-12-05 登记。首先复用五景冻结结果，在 Kitchen B、Livingroom B、真实 LectureRoom C 的历史留出相机上比较。保留 64 SPP 全量图与两角 1024 SPP 历史复核；新曲线固定四个等间隔序号（含两端）、4/16/64 SPP、两次正反序计时。同一 GPU、相机、7 次反弹、相同去噪边界。模型与加速结构常驻，计时含生成光线到返回去噪图像，不含文件写入。对照为官方 B0、同预算 RGB Lambert、当前 RGB PBR。候选只开启第 3 次反弹后的俄罗斯轮盘终止，固定其余输入。目标画质取同景同四视角对照在 64 SPP 的平均线性 MAE，仅比较实际测到且达到目标的档位。原数据的金属局部以 Kitchen 有效非发光原生金属掩码和编辑后有效几何为准；真实场景不推断金属真值。结果根目录为 `_output/paper-render-cost-v1/`。新合成场景另行冻结带真实金属、匹配绝缘体、低高粗糙度及漫反射负对照的场景，以独立真值评估。

### 渲染实测与新合成数据的登记

Linux 运行提交 `87e232a`，原实验总收据和五景汇总 SHA-256 分别为 `e2d3bf53d8ab07eac41bde949c28155ffa069937ada477444fd808e292a48179`、`db219d711f2fa2bf77f79813e736b48e02ee5888eee94459d81663309ade1ab5`。原始逐相机计时存 `paper-render-cost-v1/<场景>/<模型>/timing.json`。两个重复用于计时，保持同一渲染种子。每相机先取两次耗时中位数，再按相机平均。

新场景 Alloy Gallery 在 Windows 独立生成。四个同形同基色圆环交叉组合 Metallic 0/1 和 Roughness .12/.44，另含消光背景与投影遮挡物。两条长宽不同的发光面、三组预定能量，48 个固定标定相机分为 32/8/8。每灯况独立运行 128 SPP、7 次反弹的 Blender/Cycles；A 灯输出几何与材质通道。单灯实验只用 A 训练，双灯实验单列，C 灯锁为最终改灯评估。该资产用于诊断明确材质差异；广泛适用性另由原有完整场景及实拍结果约束。

### 新场景数据验收

Alloy Gallery 已生成全部 48 个相机、3 个灯况的 144 张原生线性 RGB，共 528 个 EXR。Windows `../PBR-paper-render-v1/alloy-gallery/` 包含源场景、每相机逐图哈希、材质及灯光参数和相机划分。8 个开发相机抽检 385 次圆环几何命中，其中 384 次同时与 Metallic、Roughness 标记吻合。全部相机均看到所有四类材质，每类每相机至少 1,443 个像素。32 个 A 灯训练相机的 RGBD 生成 200,000 点初始化 PLY；C 灯和测试相机未用于该初始化。发布收据 `release.json` SHA-256 为 `0b83f1238927509a3891cf15ba6628a0abc51e954365e85bb467d893b31fc6e4`，生成和核验实现收录于 `68f3a76`。数据准备完成，方法在该新场景上的改灯分数尚待独立试验。

### 四视角扫描以外的配对复核

在查看扫描结果前预定 16 SPP 为确认档。对同一组四模型补测其余全部有配准改灯真值的留出相机，Kitchen 46、Livingroom 46、LectureRoom 9，共 101 个；每模型每相机独占 GPU、预热后测一次，模型顺序与扫描相反。以新补测的 101 个相机单列配对误差与耗时，再合并首轮 12 个相机报告全体 113 个的覆盖。等画质仍执行平均线性误差不增加的严格口径，另报相机配对区间、感知分数及 Kitchen 金属区域，不用 16 SPP 之外的插值作确认结论。输出为 `paper-render-cost-v1/confirmation/`。

### 64 SPP 原有数据结果与着色归因设计

评分提交 `68f3a76`。Kitchen B、Livingroom B、LectureRoom C 共 113 个历史留出相机。只用原光 RGB 的 PBR 相对等预算 Lambert 在 41/50、50/50、13/13 个相机降低全图线性 MAE，三景均值分别从 0.15794 降至 0.14589、从 0.06446 降至 0.04962、从 0.46021 降至 0.41977。对光照变化量的误差也分别从 0.14073 降至 0.13346、从 0.15563 降至 0.11028、从 0.23567 降至 0.21110。官方 B0 的全图 MAE 分别为 0.08656、0.01503、0.32685。LectureRoom 使用实际 A、C 两灯同相机 HDR 照片。真实 Classroom 的 35 角、Conference 的 24 角只有原光参考。上述实拍数据无逐像素金属真值。

Kitchen 50 角共 20 角有有效原生金属，合计 167,181 像素。64 SPP 时 RGB 金属 MAE 从 Lambert 的 0.07148 降至 PBR 的 0.06108，差 −0.01041，95% 相机配对区间 [−0.01435, −0.00521]。金属光照变化量 MAE 从 0.21289 降至 0.17061。最亮 10% 金属的 MAE 从 0.07190 升至 0.08268，差值区间 [−0.00226, +0.02306]。带原生材质监督的同一编辑 PLY（`b9935905`）仅切换着色，金属整体从 0.01772 降至 0.00998，高光从 0.05310 降至 0.04324；两项区间均小于零。把材质真值辅助和单 RGB 拟合分别报告。首轮扫描计时包 `paper-results.tgz` SHA-256 为 `2ee6ffeb5ec40c7eaa15947c7b36e5be9621c0dcd7b1f7f05e82b09e7ab5a8e6`。Windows 表、逐视角记录和全部区间位于 `../PBR-paper-render-v1/report/`。检查发现预定全图相机的局部裁剪内没有金属。改按全部金属阳性相机的像素覆盖量取 25%、50%、75% 位置，以真值像素最多的固定窗口绘图，公开裁剪坐标与掩码；统计口径不变。

新增机制对照固定 16 SPP、全部 113 个同相机改灯视角（50/50/13）。在原来只用 RGB 训练好的 PBR PLY 上仅切回漫反射着色，共享其余推理配置，与已登记的 16 SPP 微表面渲染配对。比较全图及 Kitchen 真金属、高光 MAE，保留配对区间和反例。本项为已见过的原有相机上的机制诊断。新场景独立测试继续封存。

### 训练预算复核与结果定位

五景逐项核对模型锁及两组 RGB 原始训练收据，均为相同初始 PLY 和相同顺序的 800 步。Lambert 两阶段的可训练材质均为三个基色标量，PBR 前 400 步更新基色与粗糙度、后 400 步更新金属度。每个高斯在整个拟合中涉及的材质标量数分别为 3 和 5。Kitchen、Livingroom、LectureRoom 的两组高斯数分别为 200,000、200,000、497,570。对应 Lambert / PBR 逐步计时总和为 1524.05 / 1315.48、338.37 / 340.04、343.61 / 343.31 秒。原始单次拟合足以核对预算，稳定训练加速仍待独立重复验证。运行提交为 Kitchen `a1e04377`、另两景 `507e5546`。Windows `../PBR-paper-render-v1/training-history/` 已保存五景全部成对收据及模型锁，封包 SHA-256 为 `0dfcd70f136ac1187b0fa71db1b3f5a439bcc50fc443b8a8cfcb0b669e0e6786`。原有模型上的新增着色消融使用提交 `87f4e03`，产物在 `_output/paper-render-cost-v1/shader-only/`。
