# MorphoQuant MQ-E03-R Lite (CPU only)

目标：解释 E02A-R 的周长偏差，不训练、不重新下载、不自动修正参考掩码。所有诊断为相对于发布的人工参考掩码；不能视为物理真值、因果证明或独立模型测试。

## 在第一台 Ubuntu 操作
```
conda activate /mnt/2t/conda_envs/morphoquant
cd /mnt/2t/MorphoQuant
tar -xzf MorphoQuant_MQ_E03_R_Lite.tar.gz
python MorphoQuant_MQ_E03_R_Lite/selftest.py
python MorphoQuant_MQ_E03_R_Lite/e03.py --out results/MQ_E03_R_smoke --limit 20
cat results/MQ_E03_R_smoke/summary.json
python MorphoQuant_MQ_E03_R_Lite/e03.py --out results/MQ_E03_R_Lite
cat results/MQ_E03_R_Lite/summary.json
python MorphoQuant_MQ_E03_R_Lite/audit_efd.py --out results/MQ_EFD_R_Audit
cat results/MQ_EFD_R_Audit/summary.json
tar -czf MorphoQuant_MQ_E03_R_Lite_results.tar.gz -C results MQ_E03_R_Lite MQ_EFD_R_Audit
```
冒烟必须为 SMOKE_ONLY，accepted_leaves=20、accepted_pairs=60、excluded_leaves=0；否则 SMOKE_FAILED，不执行完整实验。

本修正版只修复 E02 前景标识 True/False/数值的解析（不修改掩码或放宽极性检查），以及冒烟状态判定。

若未下载 EFD，可省略外部审计和打包时的 MQ_EFD_Audit。默认输入：
- data/raw/salma/SALMA Benchmark Dataset.zip（官方 MD5 与上轮 SHA256 均核对）
- results/CS_V2_E02A_R_Lite/metrics.csv + sources.csv（须保留）
- data/raw/efd/data.zip（可选，仅外部审计）
可用 --baseline、--salma、--efd 显式指定路径。输出目录必须不存在，以免覆盖旧结果。无需安装新依赖，原环境导入正常就不要重装 requirements。日志每25片叶子刷新一次；整套真实掩码需多次周长、平滑、距离计算，运行耗时未实测，CPU/内存取决于最大叶片尺寸；单进程逐叶处理。图像不重采样；为加快计算按四张掩码并集裁剪、增加背景 padding，原像素尺度不变。若冒烟失败，先上传 summary 和 issues，不要继续完整运行。严重输入错误可能直接抛出异常而不写 summary。

## 设计固定（探索性，非正式预注册）
- 仅保留 E02A-R 三种主要方法共同有效的3365个键，10095对；主数据3027，低对比129，复杂209。严格按归档成员路径、极性、尺寸、面积、IoU、2px Boundary IoU、连通域、两种周长和圆形度重放核对。任一方法失败则整片叶排除。Optimal与SALMA变体不纳入。先冻结再诊断，不以结果删叶。
- 每一掩码 R(raw), L(8连通最大前景), F(4连通背景孔洞填充), S(对F高斯平滑后0.5二值化)。两边完全对称；0.75、1.5、3 px，以及 max(0.25, 0.005*sqrt(A_ref/pi)) px；不调参优化IoU。面积是像素数、周长为像素单位。CV RETR_LIST 全轮廓，Crofton 4方向。L/F/S 为诊断干预，可能改变真实损伤、叶缘或窄结构，不作为正确掩码。
- 定义 D(stage)=(P_pred(stage)-P_ref(stage))/P_ref(raw)。D(raw)=[D(raw)-D(L)]+[D(L)-D(F)]+[D(F)-D(S)]+D(S)。分别为连通域、孔洞、尺度敏感及剩余项。顺序相关、带符号，可相互抵消，不是因果贡献率。两种周长估计器分别计算闭合误差。记录变换前后自身IoU、面积、圆形度及空掩码。
- Boundary IoU：内部边带的像素重叠，1/2/4px及原始画幅对角线2%宽度（至少1px）；NSD为双向边界像素落在距离容差内的比例（等权边界像素，并非连续表面长度加权）；ASSD为合并双向边界像素距离均值，HD95为双向95%分位数取较大者。报告像素及等效半径归一化距离。Spearman及固定10%绝对周长误差风险AUC仅作描述，无拟合和调参，不是无参考自动质检。
- 受控实验：主数据每个物种标签固定随机种子20261213抽1片，单连通、无孔、面积>=500才参与，不替补；在同一人工掩码上删除相同像素数，目标IoU0.95/0.98（实际取最近可实现值），距离顺序侵蚀、方向局部切除、近边界随机散点删除三种构造。记录实际IoU、连通域、孔洞、形态误差。仅说明形状构造机制，不是对真实算法的因果证明。
- 物种描述：主数据每个标签至少10片，对各性状使用所有方法/阶段共同有效叶片。圆形度差异阈值0/.02/.05/.10；面积及周长用两参考中位数均值归一化的差异0/.05/.10/.20。另固定原始参考差异>.05(圆形度)或>.10(面积、周长)的物种对，统计各阶段参考自身排序变化以及预测排序变化。阈值为探索性，不代表生物学重要差异。未确认植株/扫描层级，不做总体显著性检验；物种对不独立。
- 外部仅列举精确路径键及形状相同候选对，不能证明ROI语义一致，不输出外部测量结果，等待元数据/旋转/人工修正规则核验。

## 输出
summary.json：状态、哈希、覆盖率、版本；REVIEW_REQUIRED 仅表示冻结队列完整重放，非科研立项通过。
frozen_cohort.csv、baseline_selection_audit.csv、issues.csv：样本/排除/选择偏差诊断。
mechanism_pairs.csv：每方法每叶一行，四尺度×两估计器带符号分解、闭合误差及风险指标。
stage_metrics.csv：raw/lcc/filled/四个平滑尺度（7阶段），参考/预测分别记录面积、周长、圆形度、自身IoU、空标记。
decomposition_summary.csv、size_strata.csv：按子集、方法、原始IoU阈值(0/.95/.98)、尺度、估计器汇总及大小分层。
boundary_metrics_summary.csv：同组相关性及风险AUC。
controlled.csv、controlled_audit.csv：同IoU扰动结果与入选审计。
rank_summary.csv、rank_pairs_material.csv、rank_stability.csv、rank_cohort_audit.csv、species_medians.csv：描述性物种比较。
visual_manifest.csv、panels/*.png：按E02高IoU(>=.95)中低/中/高绝对周长误差固定挑选样本的掩码重叠图，仅供目视审核，缩略图不用于计算。
MQ_EFD_Audit/：外部文件清单、候选对应和SHA256。

## 停止与继续
先要求完整3365片重放，数值闭合误差接近机器精度；如果覆盖率不足、偏差来自错误配对或参考定义差异，先修正方法学。仅在多种方法、两种估计器出现可重复的机制证据且非单一尺度/单一物种驱动，并在独立数据确认之后考虑论文。若仅复现数字周长常识，或者排序偏差仅来自参考本身在尺度间变化，不宣称新发现。外部审计通过不是外部科学验证通过。
