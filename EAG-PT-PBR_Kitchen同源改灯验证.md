# Kitchen 同源改灯验证

Kitchen 的原光训练图像来自 `kitchen_fix.blend`（动画帧 45）。此前场景 100 使用的归档参考来自 `kitchen.blend`（动画帧 1）。二者使用相同的相机，却有不同的表面材质。本轮固定 400 步的两个模型和原有 A8 渲染，使用训练数据对应的材质重新生成 Cycles 改灯参考，检验这一差异对评分的影响。

## 源场景和帧 120

两份场景都使用 Cycles、64 样本、17 次最大反弹和相同曝光。遍历实际接入材质输出 Surface 的节点后，89 个表面材质中有 41 个着色图存在变化。对帧 120 每隔 4 像素投一条主射线，12,150 条射线的命中位置与参考相机深度相差均在 0.02 以内。这些射线全部命中墙或天花板。

| 可见表面 | 抽样像素占比 | 原光两版线性 RGB 绝对误差占比 | 着色变化 |
| --- | ---: | ---: | --- |
| 墙 | 35.11% | 55.04% | 白色 Diffuse 改为 Principled，BaseColor 为 (0.595, 0.606, 0.526)，Roughness 为 0.815 |
| 天花板 | 64.89% | 44.96% | 灰色 0.612 的 Diffuse 改为 Principled，BaseColor 为 (0.462, 0.378, 0.410)，Roughness 为 0.812 |

逐像素选择线性 RGB 误差最高的 1%，1,944 个像素全部落在墙面。射线定位了可见表面，统计量包含间接照明变化。[源文件指纹、材质图和逐射线核验](EAG-PT/_docs/kitchen-scene-source-audit.json)

## 同源参考的生成

从 `kitchen_fix.blend` 回放相机。原光启用窗光源，场景 100 隐藏窗光源并显示场景原生的 `inserted-sphere`。两个状态都隐藏暗窗替代物。球心为 (1, 0, 2.25)，三个轴上的直径为 (0.564, 0.564, 0.570)，白色发光强度为 12。新参考均为 540 × 360，使用 Cycles seed 0、自适应采样阈值 0.01 和源场景的降噪设置。参考图以线性 32 位 EXR 保存，分别输出 Image、Depth、Normal、Emit。

| 视角 | 40 | 120 | 240 | 320 | 128 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 新原光回放与训练导出的全帧线性 RGB MAE | 0.0000768 | 0.0000148 | 0.000112 | 0.000225 | 0.0000180 |

五帧的深度有效性逐像素一致。四个正式视角均看不到新灯球。额外选取的帧 128 用于检查光源本体。同源 Cycles 与归档 Cycles 的灯球掩码 IoU 为 0.9956。此帧独立于四帧评分。

原光发布包包含 400 个相机、七个 pass、2,800 张 EXR 和 20 万点的点云。旧 Windows 导出器把动画帧写成固定的 `0001`，文件实际位于 `0045`。发布包已修正文件名，保留全部相机位姿和原始像素。350 个训练视角与 50 个测试视角沿用原划分。全图内容指纹 `b2e65e551c26de2546ee0ee2b3b46d09dca8145eb482e7737dd0346adef3819c` 与 Linux 实测一致。修正后的相机清单 SHA-256 与 400 步训练输入清单一致。

配对测试包覆盖全部 50 个留出视角。原光直接复制训练源导出，改灯从同源场景重新渲染，合计 400 个 32 位 EXR，已逐文件解码并复验哈希。改灯渲染累计 1,223.86 秒，五次独立原光回放累计 66.65 秒。发布时使用的五帧 RGB MAE 上限 0.001 用于辨识此次 Kitchen 导出的源版本。50 帧中，48、128、176、256、328、360 可见灯球发光核心。

| 产物 | 清单 | SHA-256 |
| --- | --- | --- |
| 400 视角原光 | `Kitchen-same-source-original400/dataset-release.json` | `e1209fb213884e190e212e1cc1b8f13191a7977114fa6e9263243aadb288620a` |
| 50 视角配对测试 | `Kitchen-same-source-test50-20261130/manifest.json` | `e74aa0f94223236676721535bab613b735a4e7ce443f68ec095bd08b9fb285ba` |

## 相同渲染更换参考后的复评分

两组模型和两种预算都沿用此前保存的原始与去噪 EXR。正式四帧为 40、120、240、320，A8 使用 64 SPP、7 次反弹、tmin 0.01，启用 NEE、MIS，关闭 RR。以下 PSNR 与 LPIPS 使用裁剪 sRGB，FLIP 使用线性 HDR 输入。各帧 PSNR 的算术均值用于晋级判定。

| 预算 | 模型 | 原光去噪 PSNR | 改灯原始 PSNR | 改灯去噪 PSNR | 改灯去噪 LPIPS | 改灯去噪 FLIP |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 30 | AOV 对照 | 28.9767 | 23.8378 | 29.18686 | 0.07937 | 0.14987 |
| 30 | 扩展组 | 28.9863 | 23.8393 | 29.18681 | 0.07932 | 0.14990 |
| 400 | AOV 对照 | 28.3655 | 23.7179 | 29.02764 | 0.07812 | 0.15128 |
| 400 | 扩展组 | 28.3680 | 23.7192 | 29.03230 | 0.07826 | 0.15112 |

修订参考后，扩展组相对同预算对照的改灯去噪 PSNR 分别变化 −0.00005 dB 和 +0.00466 dB，两者均满足 −0.2 dB 的门槛。400 步扩展组同一批 EXR 对归档参考为 17.4918 dB，对同源参考为 29.0323 dB。11.5405 dB 的差距衡量参考版本的影响。先前测得的原光单反弹线性误差下降 5.63% 使用训练源数据，可继续按原有缓存标定消融解释。

| 400 步扩展组，场景 100 | 帧 40 | 帧 120 | 帧 240 | 帧 320 |
| --- | ---: | ---: | ---: | ---: |
| 归档参考去噪 PSNR，dB | 15.39 | 18.35 | 18.93 | 17.29 |
| 同源参考去噪 PSNR，dB | 22.97 | 46.16 | 25.08 | 21.92 |
| 同源去噪线性 RGB MAE | 0.008041 | 0.001126 | 0.006256 | 0.013549 |

![帧120的原光、改灯及帧128的可见灯球，与A8的同曝光对照](EAG-PT/_docs/kitchen-same-source-comparison.png)

## 剩余误差的位置

400 步扩展组四帧的同源改灯全图去噪线性 RGB MAE 为 0.007243。用两场景的差图衡量改灯响应，MAE 为 0.073177。场景 100 的粗糙漫反射区 MAE 为 0.002106，金属区为 0.023071。金属区约占四帧全部像素的 1.94%，贡献约 6.2% 的绝对误差。

关掉的窗光区域占四帧像素的 6.36%，贡献了 40.22% 的改灯绝对误差。按原光发光强度至少为窗光标称值的 99%、距边缘至少两像素选出的核心，有 26,244 个像素在改灯参考中深度未命中，GT 亮度均值约为零。A8 在这些像素的原始与去噪亮度分别为 0.04929、0.04948。帧 40、240、320 的窗核心去噪亮度分别为 0.06108、0.03032、0.06089。渲染分量显示三帧窗核心的相机可见自发光均值均小于 0.0001，主要能量来自反射。帧 120 看不到窗光。

| 已关窗光像素的去向 | 像素数 | 全图绝对误差份额 |
| --- | ---: | ---: |
| 背景，窗内核心 | 26,244 | 23.16% |
| 背景，过渡带 | 17,060 | 13.67% |
| 可见表面，过渡带 | 6,152 | 3.39% |

额外的帧 128 中，A8 主射线发光与同源 GT 发光区域的轮廓 IoU 为 0.9823，中心相差约 1.43 像素，区域内平均亮度为 11.53，GT 为 11.92。该指标的 GT 区域取 Emit 大于 1e-6，A8 取主发光超过 GT 区域中位亮度的一半，与前述新旧 Cycles 灯球核心 IoU 的阈值不同。

下一项对照应固定当前 PLY 和灯球，记录场景 100 中穿过原窗光平面的主射线所命中的 Gaussian ID、深度、累计透明度和发光概率。利用源场景窗框及原光训练相机界定候选 Gaussian，比较剔除前后的窗内、窗缘和相邻真实表面，确认哪一层几何提供了多余反射。窗内黑色像素只用于评分。当前定位支持先检查旧窗几何与透明度，暂缓全场 Metallic 训练。

## 帧 120 的光路核验

用同源 Cycles 另外渲染未降噪的多层 EXR。将 Diffuse、Glossy、Transmission 的颜色分别乘以对应的直接和间接分量，再加入自发光和环境，可重建 Combined。原光和改灯的重建 RGB MAE 分别为 `1.73e-8` 和 `9.20e-9`。

| Cycles 全帧平均线性亮度 | 原光 | 改灯 |
| --- | ---: | ---: |
| 直接反射 | 0.048010 | 0.032613 |
| 间接反射 | 0.051013 | 0.018896 |
| 自发光和环境 | 0 | 0 |
| Combined | 0.099023 | 0.051509 |

帧 120 改灯后，67.6% 的亮度降幅来自间接光。天花板的直接光由 0.037541 升至 0.040683，间接光则由 0.047180 降至 0.017621。两者的变化方向不同，全帧亮度只能检验净效果。[原光多层分解](EAG-PT/_docs/kitchen-cycles-transport-120-original.json) · [改灯多层分解](EAG-PT/_docs/kitchen-cycles-transport-120-relit.json)

帧 120 场景 100 提高到 256 SPP 后，原始 RGB MAE 由 0.012510 降至 0.006551，去噪 MAE 由 0.001126 变为 0.001134。固定 256 SPP，将反弹上限从 7 提至 17，去噪 MAE 为 0.001323，单帧耗时由 69.79 秒升至 146.38 秒。此视角继续使用 7 次反弹。

1 次反弹的实验还暴露了 A8 分量归类问题。旧内核把 BSDF 采样后第一次击中光源的辐射计入间接光。修正后，场景 100 的 1 次反弹间接分量逐像素为零。7 次反弹的直接与间接亮度为 0.031711 和 0.019951，可与 Cycles 的 0.032613 和 0.018896 比较。Linux 使用 CUDA 12.8 为 RTX 4090 独立重编，通过材质前后向、单反弹有限差分及三个固定种子图像回归。三个回归的总 RGB 最大绝对变化均不超过 1.70e-6。

## 实验记录

400 步扩展 PLY 的 SHA-256 为 `e57b23fc4cabef5d3c9216d1d9991e901b53ece00e3df58f652763991f00cc17`。本轮复用训练提交 `750f68b` 的 checkpoint。64/256 SPP 渲染审计使用 `814bb08`，反弹长度对照使用 `e4a2905`，数据发布脚本为 `ec21bfa`，A8 分量修正为 `2aea2f2`，窗内与边缘分区为 `645f3ba`。Linux 独立工作树的 `EAG-PT/_output/kitchen-gt-reference-v1` 保存五帧参考、逐像素来源哈希、完整评分、编译日志和核验结果。`_output/kitchen-gt-audit-*` 保存新增 A8 EXR。功能工作树的默认 `_output/tracer-lib` 已切换至通过验证的新扩展。旧二进制保存在 `kitchen-gt-reference-v1/tracer-previous`。[逐帧指标、模型指纹与运行记录](EAG-PT/_docs/kitchen-same-source-validation.json)

## 复现入口

以下命令从源码仓库的 `EAG-PT/` 目录运行。将环境变量指向各自的场景文件、训练数据和独立输出目录。

```bash
python _scripts/package_kitchen_original.py --dataset "$DATA" --output "$ORIGINAL400"
python _scripts/package_kitchen_original.py --verify "$ORIGINAL400" --dataset "$DATA"
blender --background "$KITCHEN_BLEND" --disable-autoexec --python-exit-code 1 \
  --python _scripts/render_kitchen_source_pair.py -- --cameras "$DATA/transforms.json" \
  --output "$REPLAY" --frames 40 120 240 320 128 --states original
blender --background "$KITCHEN_BLEND" --disable-autoexec --python-exit-code 1 \
  --python _scripts/render_kitchen_source_pair.py -- --cameras "$DATA/transforms.json" \
  --output "$REPLAY" --test-split --states relit
python _scripts/package_kitchen_test_reference.py --dataset "$DATA" --renders "$REPLAY" --output "$TEST50"
python _scripts/package_kitchen_test_reference.py --verify "$TEST50"
python -m _scripts.score_kitchen_reference --experiment _output/kitchen-cache-750f68b-400 \
  --paired-root "$REPLAY" --scores-out "$SCORES"
```

后续配对训练默认从 `_data/kitchen-same-source/relit` 读取同源参考。Linux 已部署本轮五帧，Windows 本地发布包包含完整 50 帧。指定完整包时，可给 `_scripts/kitchen-render-loss.sh` 传入 `--dataset "$ORIGINAL400" --relit "$TEST50/relit"`。完整原光包沿用原训练切分。程序按相机矩阵匹配测试参考，并识别新发布的 `Image` 与历史归档的 `Radiance-exr` 目录。
