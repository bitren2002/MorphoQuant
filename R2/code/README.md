# MorphoQuant MQ-E09C-R2-Audit

## 目的

验证 E03/E04 历史联合裁剪（SALMA 为参考及三种预测掩码的联合框，EFD 为参考及预测的联合框）是否影响 E08B/R1 中固定尺度变体的预测侧特征。仅执行一次预测侧六阶段重放。不会修改原始结果、训练分割模型或下载数据。

- 输入队列冻结：SALMA 10,095 对；EFD 762 对；共 10,857 对。
- 裁剪仅依据当前预测掩码的前景 bounding rectangle，原生网格，无缩放，固定 14 像素零填充（ceil(4*3)+2）。不读取参考掩码像素，也不读取其他方法的掩码来确定裁剪框或平滑尺度。
- 六阶段：raw、lcc、filled、px075、px15、px3。保持历史的 OpenCV 8 连通最大分量选择（面积并列取标签顺序首个）、4 连通背景填孔、float32 高斯平滑、常数零边界、>=0.5 二值化。三个尺度独立施加于 filled，不连续累积平滑。
- 比较面积、四方向 Crofton 周长、OpenCV RETR_LIST/CHAIN_APPROX_NONE 闭合弧长总和，以及空掩码标记。面积和空标志精确相等；周长使用 rtol=1e-12、atol=1e-8（像素单位），另记录严格数值相等。空阶段保留零周长及空标志，不排除。两种估计器均计内部边界。
- raw 阶段必须通过容差核验；下游复算保留冻结 raw 周长/面积与冻结 E08B 的 prediction-only pure_smoothing 作为固定测量锚点。只替换历史 lcc/filled/px075/px15/px3 预测侧字段。这保证参考相对误差标签与 MMQA-S 不被本轮重定义。新旧六阶段数值均保留供审计。
- 对 T/TS/F、S-after-T、early/late、基础特征、两种估计器及所有五次物种划分进行同一运行环境下的前后比较。保持原参考周长及误差阈值、开发/留出分组、逻辑回归设置、随机种子、并列规则和复核预算。另复算 R1 新增 Area-dev、Perimeter-dev、LR-Basic+S、LR-Multi+S 等。使用参考标签仅限评价和开发集拟合/阈值校准。
- **本核验只覆盖固定像素尺度及指定队列/实现。** 不对历史 reference-derived relative005 尺度或其他参考侧指标主张不变性；不代表已证明一般意义上的裁剪不变性或新的独立泛化验证。

## 本机执行（第一台 Ubuntu）

将 tar.gz 放至 `/mnt/2t/MorphoQuant`。原 morphoquant 环境无需新增依赖。

```bash
conda activate /mnt/2t/conda_envs/morphoquant
cd /mnt/2t/MorphoQuant
tar -xzf MorphoQuant_MQ_E09C_R2_Audit.tar.gz
(cd MorphoQuant_MQ_E09C_R2_Audit && sha256sum -c MANIFEST.sha256)
python MorphoQuant_MQ_E09C_R2_Audit/selftest.py
```

自检故意模拟阶段差异及 raw 错误，因此日志有一次构造的 issues=1；最后必须为 `R2 SYNTHETIC PIXEL / ZIP PATH / STAGE DIFFERENCE / RAW REJECTION / FEATURE INVARIANCE TESTS PASSED`。

输入文件：

```bash
ls -lh "data/raw/salma/SALMA Benchmark Dataset.zip" data/raw/efd/data.zip \
 results/CS_V2_E02A_R_Lite/metrics.csv \
 results/MQ_E03_R_Lite/stage_metrics.csv \
 results/MQ_E04_Lite/{stage_metrics,frame_audit,mechanism_pairs}.csv \
 results/MQ_E08_Lite/split.csv \
 results/MQ_E08B_Lite/{pure_smoothing,ranking,per_pair_scores,group_splits,review_budget,threshold_screening,local_calibration,method_fewshot_calibration,repeat_summary}.csv
```

程序核查 15 个 CSV 的冻结 SHA256 和两个 ZIP 的 SHA256。若不匹配，先提供错误日志，不要修改哈希或跳过校验。代码包内 frozen_r1 的两个小型汇总表来自用户已经生成的 R1 数据包，供复算对照。

### 冒烟测试

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
python -u MorphoQuant_MQ_E09C_R2_Audit/audit.py \
  --out results/MQ_E09C_R2_Audit_smoke --limit 5
cat results/MQ_E09C_R2_Audit_smoke/summary.json
cat results/MQ_E09C_R2_Audit_smoke/issues.csv
cat results/MQ_E09C_R2_Audit_smoke/stage_summary.csv
```

预期 `SMOKE_ONLY`、20 对（SALMA 15，EFD 5）、120 阶段行、issues 表无数据行。若出现阶段差异，保留结果，不能将差异视为程序失败或将其剔除。raw 不一致、文件缺失、路径、形状或极性异常会阻止正式评价。冒烟不能证明完整队列不变。

### 完整核验

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
python -u MorphoQuant_MQ_E09C_R2_Audit/audit.py \
  --out results/MQ_E09C_R2_Audit
cat results/MQ_E09C_R2_Audit/summary.json
cat results/MQ_E09C_R2_Audit/stage_summary.csv
cat results/MQ_E09C_R2_Audit/issues.csv
```

输出目录必须不存在（保护历史文件）；若重试则使用新目录，如 `results/MQ_E09C_R2_Audit_retry1`。CPU 串行掩码处理，每 100 对打印进度。完整原始像素重放耗时尚未实测。

### 判断及打包

完整期望 10,857 对、65,142 阶段行。`INVARIANCE_WITHIN_TOLERANCE` 表示在当前队列与容差下，阶段、固定特征和同环境下游复算均未发现超容差差异，且冻结 E08B 表级复算通过。该状态不意味着逐位一致；另检查 stage_exact、各列 exact 计数及最大差值。`DIFFERENCES_REVIEW_REQUIRED` 表示至少一项超过容差，必须核查，而不是自动修改论文。`FAILED` 表示输入/重放/评价异常或不完整。`r1_baseline_review_required` 独立标记原 R1 汇总表与重新生成的冻结表评分之间的差异，不把这类既有差异归因于裁剪。

```bash
cd /mnt/2t/MorphoQuant
tar -czf MorphoQuant_MQ_E09C_R2_Audit_results.tar.gz \
 -C results MQ_E09C_R2_Audit
ls -lh MorphoQuant_MQ_E09C_R2_Audit_results.tar.gz
```

上传整个结果包；如失败也可打包该失败目录（先不要删除）。结果包含源相对样本标识，属于科研核验材料，不等同于已获授权的公共发布包。

## 输出索引

| 文件 | 含义 |
|---|---|
| summary.json | 状态、队列、容差、SHA256、依赖版本、差异数量 |
| issues.csv | 数据读取/路径/极性/raw 锚点异常 |
| stage_audit.csv | 逐掩码逐阶段新旧数值、差值、精确及容差相等标记 |
| stage_summary.csv | 各数据集×阶段汇总 |
| stage_mismatches.csv | 超容差阶段行（不排除） |
| feature_summary.csv | 两种估计器的每种评分特征差异 |
| feature_mismatches.csv | 超容差评分特征明细 |
| frozen_table_reanalysis/ | 原冻结阶段数据在当前环境重新评价 |
| prediction_only_reanalysis/ | 新预测独立裁剪阶段数据在同环境重新评价 |
| frozen_reanalysis_comparison.csv | 原 E08B 实际文件与同环境冻结表复算对照 |
| downstream_comparison.csv | 冻结表与新阶段表的同环境下游差异对照（含 R1） |
| r1_frozen_comparison.csv | 原 R1 汇总与当前冻结表复算对照（独立核查） |

下游浮点统计比较采用 rtol=1e-9、atol=1e-10；整数与非数值字段逐行严格相等。冻结输出和本轮两套复算均保留。排名、预算、阈值可能对并列值与微小数值变化敏感，因此即使六阶段在容差内也执行完整下游比较。脚本不会隐去细微差异。

## 开发验证范围

`--table-check` 为仅验证冻结表及复算统计的开发选项，输出 `TABLE_CHECK_ONLY`，不证明裁剪不变性；本机正式核验不应使用此选项。

实际开发时已读取用户上传的 E03/E04/E08B 代码包和冻结结果包。历史 E03/E04 的 e03.py SHA256 完全一致。e08b.py、e02_compat.py、download.py 沿用原包字节内容，下载辅助函数未被调用。已实际运行模拟 ZIP 像素重放、面积及周长比较、空阶段、非 raw 阶段差异保留、raw 错误拒绝、参考字段扰动不变性；并使用真实 10,857 对冻结结果表重放 E08B 全部统计。两次相同输入的完整下游对照为零超容差差异，E08B 冻结复算零超容差差异。R1 冻结表复算有 2 个 AUC 值差异（repeat=3，Main，MMQA-S/TS，最大绝对差 3.08164e-7），非裁剪引入，需保留记录。开发环境 OpenCV 4.13.0、NumPy 2.3.5、pandas 2.2.3、SciPy 1.17.0、scikit-image 0.26.0，与原机不同。原始两份 ZIP 未在开发环境提供，真实像素重放须在原机验证。
