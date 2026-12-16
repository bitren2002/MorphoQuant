# MorphoQuant MQ-E06 — Evidence freeze v1

2026-12-13 | 私有科研资产冻结包，不是公开发布包。

本包依据四份正式结果归档及四份代码归档生成。E02原始口径和E03初版仅保留于历史项目，不进入主分析。所有正式图表可由 rebuild.py 重新生成。主数据高IoU比较统一使用 E03 冻结三方法共同队列，SALMA n=578（非 E02 的595）。负结果保留，不把统一平滑当作普遍准确性改进。

## 内容
- `frozen/`: 原始 E02A-R、E03-R、E04、E05 代码和结果压缩包，字节保留。包含旧结果中的诊断掩码图；不要直接公开上传。
- `figures/`: 主图6幅和补图2幅，SVG及600 dpi PNG；图注见 supplement/FIGURE_CAPTIONS.md。
- `tables/`: 主表T1–T5与补表S1–S18；数字由 rebuild.py 计算或从正式输出转录，并在 EVIDENCE_MAP.csv 标出来源、口径和适用范围。
- `supplement/`: 英文补充方法及图注、查新文献矩阵（非系统综述）。
- `release/`: 许可审计、复现流程和本机环境/哈希采集脚本。
- `audit_summary.json`, `EVIDENCE_MAP.csv`, `MANIFEST.sha256`: 结果级一致性审计及完整性清单。

## 核验状态
E02与E03的10,095组原始数值逐项一致；E03到E05哈希一致；372个受控扰动满足相同IoU及拓扑约束；重新从E03叶片阶段记录计算2,000次条件标签Bootstrap，重现主结果。未获得原始数据ZIP，未独立重跑全部像素实验。代码归档是此前交付版本，需本机采集实际执行源文件哈希和完整依赖以最终确认。SALMA Zenodo许可本轮无法重开，需保存正式许可与引文记录。Dryad CC0政策已核实。代码许可尚未获得作者/机构确认，无新公开DOI。

## 复现
`sha256sum -c MANIFEST.sha256` 先校验。独立环境中 `python -m pip install -r requirements_rebuild.txt`，`OPENBLAS_NUM_THREADS=1 python rebuild.py` 重新生成图表。重建不会覆盖 frozen 文件，生成图表可能因绘图库版本而略有渲染差异。详见 release/REPRODUCE.md。

## 写作决策
可开始论文初稿；尚不能宣称所有数据集改善、真实物理精度提升、正式不确定度估计或全部实验独立复现。主结论是数字轮廓测量协议依赖性及 SALMA 条件下的种间比较敏感性。保留EFD负结果，不要求新增大规模实验。提交前完成许可、环境和执行源文件核验，并核对 Current Science 最新作者指南（本轮未获得可确认的最新官方图表格式条款，因此未宣称完全符合期刊规格）。
