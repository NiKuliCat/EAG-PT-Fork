# Kitchen 材质交付与改灯验证

## Stage 1 交付

交付的 AR 模型含 200,000 个高斯，SHA-256 为 `e57b23fc4cabef5d3c9216d1d9991e901b53ece00e3df58f652763991f00cc17`。Linux 工作树中的路径为 `EAG-PT/_output/kitchen-cache-750f68b-400/render/optimized-2d-gaussians_pbr_ar.ply`。它保存 BaseColor、Roughness 及冻结的 Metallic 初值。入射辐亮度的三个增益只用于原光单反弹估计；场景编辑 A8 从 PLY 上的材质重新进行路径追踪。

| 50 个留出视角，线性 MAE | 起始模型 | 同预算 AOV 对照 | 交付模型 |
| --- | ---: | ---: | ---: |
| BaseColor | 0.009344 | 0.005959 | 0.005957 |
| Roughness | 0.004423 | 0.002303 | 0.002308 |
| Roughness 边界 | 0.044357 | 0.039263 | 0.039279 |
| Roughness 内部 | 0.003662 | 0.001599 | 0.001603 |

上表按 9,539,466 个深度有效且非发光的像素汇总。保留 11,048 个可见但全部材质通道同时为零的标签。单列有材质信号的 9,528,418 个像素，BaseColor、Roughness、边界和内部 MAE 分别为 0.005891、0.002207、0.038972 和 0.001509。全可见区域中，BaseColor 三通道的 R² 分别为 0.9752、0.9881、0.9880，Roughness 为 0.9981。BaseColor 像素误差和 Roughness 误差的第 95 百分位分别为 0.02618 和 0.00613。边界误差较大，主要可见于餐具、窗框与台面交界。[50 视角逐帧指标、输入指纹和一步交接](EAG-PT/_docs/kitchen-stage1-test50.json) · [训练标签与源材质核对](EAG-PT/_docs/kitchen-stage1-training-label-audit.json)

![四个预定相机的 BaseColor、Roughness 真值、预测和等尺度误差](EAG-PT/_docs/kitchen-stage1-test50-materials.png)

两组均从 SHA-256 为 `b15031264a8a846bd3e34b81f282eb5d298bd39f72c479b266a5c7571546f599` 的已有 400 步模型独立重开。额外的 400 步实验组覆盖全部 350 个训练相机，seed 0，每步从 32 个视角组建 194,400 条射线，训练使用 16 SPP。两组采取相同的相机与像素序列。实验组训练循环耗时 301.33 秒，PyTorch 峰值分配 248,312,832 字节。旧四角 30 步短跑、独立重开的两个 400 步结果以及原光增益的独立消融另有完整记录。[训练配置、采样哈希和逐步损失](EAG-PT/_docs/kitchen-stage-validation.json) · [同预算实验结果](EAG-PT-PBR_Kitchen二轮验证.md)

阶段交接使用训练帧 101，在该帧上的 76,592 个金属像素与电介质像素共同参与验证。正式 Stage 2 入口将 Metallic 初始化到 0.05，新建 Adam 后运行一步，梯度 L2 为 0.001270；5,864 个高斯上调，5,777 个下调。保存并重载 ARM 后，同一帧的 Smooth L1 从 0.162725 降为 0.161837，冻结字段在往返序列化精度内一致。Stage 1 本身在 50 个留出视角的 166,976 个金属正例上的 MAE 为 0.9162，召回率为零。正式的 Metallic 拟合使用独立的 30 和 400 步预算。[Metallic 训练和采纳协议](EAG-PT/_docs/kitchen-stage2-metallic-protocol.json)
