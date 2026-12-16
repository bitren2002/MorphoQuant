# MorphoQuant MQ-E04 Lite / v1.0

第一台 Ubuntu。CPU-only，复用 MQ-E03-R 的测量函数和原 Conda 环境，无模型训练。

## 输入与来源

- `data/raw/efd/data.zip`，必须与 E03-R 外部审计 SHA256 `09ee8857b22b711f2cde74dd716e48ec5370532eff4880118f31740f16e9450a` 一致。这是此前本地记录的哈希，不是 Dryad 官方校验和。
- Dryad https://doi.org/10.5061/dryad.6t1g1jxdh
- 工作流及 JSON schema https://maple60.github.io/leaf-contour-efd/usage.html
- 官方说明为先旋转，后自动二值化，在相同标签层上编辑，再提取最终轮廓；本代码不进行任何旋转、缩放、配准或按 IoU 搜索对应关系。

已对用户 EFD 真实清单做路径重放：776 个唯一 reference/prediction 候选（排除 `__MACOSX` 和 `._` 文件，删除预测 stem 最后的 `_otsu`），776 个唯一 rotated PNG、763 个唯一 JSON、776 个唯一 crop 与 contour CSV。尚未取得原始数据像素/JSON 内容，实际可用数量可能更小。

## 执行

```bash
conda activate /mnt/2t/conda_envs/morphoquant
cd /mnt/2t/MorphoQuant
python MorphoQuant_MQ_E04_Lite/selftest.py
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python -u MorphoQuant_MQ_E04_Lite/e04.py --out results/MQ_E04_smoke --limit 20
cat results/MQ_E04_smoke/summary.json
cat results/MQ_E04_smoke/issues.csv
```

冒烟在两个数据组之间交替选取，不按 IoU 筛选。`SMOKE_ONLY` 为全部选中候选均完成；`SMOKE_REVIEW` 为有排除或零有效记录，检查 `frame_audit.csv` 和 `metadata_diagnostic.json`，不通过人为强行对齐来扩大覆盖。若少数缺元数据、尺寸异常已被正确排除且有效样本正常，可继续；若所有或绝大多数失败，先发冒烟结果。每次使用新输出目录（程序拒绝覆盖）。

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python -u MorphoQuant_MQ_E04_Lite/e04.py --out results/MQ_E04_Lite
cat results/MQ_E04_Lite/summary.json
tar -czf MorphoQuant_MQ_E04_Lite_results.tar.gz -C results MQ_E04_Lite
```

## 口径

1. 同组、同图像 stem + ROI index 唯一对应，JSON source、Otsu method、rotation.angle_deg、rotated_size、ROI 数据、旋转图像尺寸、两掩码尺寸和二值/极性规则共同核验。JSON尺寸列表允许两种维度书写顺序，但实际旋转图像尺寸必须精确相同；不改像素。
2. `documented_frame_supported` 表示官方工作流及元数据支持，非绝对几何真值。最终轮廓 CSV 的 x/y 像素坐标与参考掩码边缘另行计算距离诊断（95% 点距边界≤2 px 为 consistent）；对不同 contour_check 独立汇总，不能将坐标约定未核实的样本误称独立坐标验证通过。无元数据或尺寸不符的样本仅保留各自原生像素描述，不计算配对误差。
3. 保持 E03-R 固定尺度（0.75、1.5、3 像素及 0.005 等效半径）、LCC → 填洞 → 平滑顺序、Crofton/OpenCV 和原始参考周长固定分母。输出原始/各阶段 IoU、面积/周长/圆形度、自身漂移及边界指标。空掩码处理阶段单独失效，保留原始记录。分组/编辑状态/轮廓一致性及 IoU≥0.90/0.95/0.98 分层。阈值为探索性门槛。
4. `scan_label` 来自 source.image_id，不推断植株；Quercus 包含两个物种，直接保存 `published_species_name.csv` 供人工核验，不把目录当作物种，不做三物种的总体排序推断。
5. 正式输出 `REVIEW_REQUIRED` 的预设操作门槛为有效配对≥100且 IoU≥0.98 的样本≥30；否则 `REVIEW_EXTERNAL_COVERAGE`。不是论文创新自动通过标准。自动二值掩码和人工修正掩码可能采用不同叶柄/损伤处理定义，需检查诊断图。

## 输出

`summary.json`, `inventory.csv`, `frame_audit.csv`, `issues.csv`, `metadata_diagnostic.json`, `unverified_native_traits.csv`, `mechanism_pairs.csv`, `stage_metrics.csv`, `decomposition_summary.csv`, `boundary_metrics_summary.csv`, `reference_drift.csv`, `visual_manifest.csv`, `panels/`, `published_species_name.csv`（如唯一）。空输出表可能为无列 CSV。

## 测试与限制

模拟 ZIP 端到端通过：正确配对、macOS过滤、错 ROI/尺寸不符/缺 JSON 拒绝、分解闭合、原始像素计算。真实路径清单重放通过。真实原始 ZIP 未在开发机获取，不能提前宣称外部验证通过。依赖复用 E03-R；已有环境自检成功则不重装。`--synthetic` 仅用于自检，正式运行不得使用。
