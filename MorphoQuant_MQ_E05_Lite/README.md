# MorphoQuant MQ-E05 Lite / v1.0

第二台 Ubuntu。CPU-only，无新模型；固定已有真实 E03-R 队列，统计分析复用全部阶段结果，像素实验仅选用原 E03-04 的64个固定物种标签代表样本（不补抽）。

## 所需输入（从第一台复制，无需重复下载）

```
/mnt/data2t/MorphoQuant/
  data/raw/salma/SALMA Benchmark Dataset.zip
  results/CS_V2_E02A_R_Lite/metrics.csv
  results/CS_V2_E02A_R_Lite/sources.csv
  results/MQ_E03_R_Lite/summary.json
  results/MQ_E03_R_Lite/stage_metrics.csv
  results/MQ_E03_R_Lite/controlled_audit.csv
```

锁定用户已上传的真实 SHA256：SALMA `10f989b0813f67f67ab231966b42c9054242899859b46818824d76888ab21598`；E02 `111f18f59578e03db3e266cb59d9dfd26421f47c29ae46e0d5fabeecba27b938`；stage `5a440a389e41270411207f4476adfd3244bf90938053305d2ac8e94a16c19dcf`；control audit `56c81a5be890cb698735a9a0c6be32588eda8c6c46e2d40840d5e48a83251751`。必须直接复制文件字节，不用 Excel 打开另存。校验3365片/70665阶段记录/64个控制样本。不要在第二台重复跑E02/E03。

## 安装和执行

```bash
conda create -p /mnt/data2t/conda_envs/morphoquant python=3.11 -y
conda activate /mnt/data2t/conda_envs/morphoquant
cd /mnt/data2t/MorphoQuant
python -m pip install -i https://pypi.org/simple -r MorphoQuant_MQ_E05_Lite/requirements.txt
python MorphoQuant_MQ_E05_Lite/selftest.py
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python -u MorphoQuant_MQ_E05_Lite/e05.py --out results/MQ_E05_smoke --limit 5 --reps 100
cat results/MQ_E05_smoke/summary.json
cat results/MQ_E05_smoke/issues.csv
```

若 pip 无法提供 OpenCV：使用同一 Conda 环境 `conda install -c conda-forge numpy=1.26.4 pandas=2.2.3 opencv=4.11 scikit-image=0.25.2 scipy=1.15.3 pillow=11.2.1 requests=2.32.5 -y`，不要再重复 pip 安装 OpenCV。若已有兼容环境可复用。

冒烟 `SMOKE_ONLY` 为有控制结果且无像素运行异常；`SMOKE_REVIEW` 需检查。几何不合格的样本在 `controlled_audit.csv` 记录，不算程序崩溃。冒烟不作研究结论，因 bootstrap 次数较少且控制样本不完整。

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python -u MorphoQuant_MQ_E05_Lite/e05.py --out results/MQ_E05_Lite
cat results/MQ_E05_Lite/summary.json
# 单独运行来源审计（不重复E05主体；可能需要读取较多扫描大图）
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python -u MorphoQuant_MQ_E05_Lite/scan_audit.py --out results/MQ_E05_Scan_Audit
cat results/MQ_E05_Scan_Audit/summary.json
tar -czf MorphoQuant_MQ_E05_Lite_results.tar.gz -C results MQ_E05_Lite MQ_E05_Scan_Audit
```

若来源审计尚未完成，可先打包 MQ_E05_Lite 目录。程序拒绝覆盖输出目录。`--synthetic` 仅用于自检。正式运行 `--reps` 默认2000，勿按结果修改参数。

## 六项实验

- E05-01 拓扑约束：8连通前景、4连通背景的数字简单点删除。三种优先级（边缘侵蚀、方向切除、边缘周期性凹口）同叶片同目标 IoU=.95/.98 精确删除同数像素；最终全局核对单连通、零孔洞，不合格时整组三方法舍弃。不再使用散点随机孔洞。为控制成本，参考面积较大的掩码采用整数2的幂网格缩减，目标≤60000原生缩减前估计面积，报告 grid_factor 与实际面积；因此此项仅为受控几何验证，不作为原生600 dpi误差效应量。固定种子，不补抽。
- E05-02 处理顺序：LHS / HLS / SLH / LSH，L=最大连通域，H=填洞，S=σ3像素。分别记录逐步差及剩余差、参考自身IoU，顺序敏感不是因果贡献。
- E05-03 分辨率：整数1/2/4倍网格缩减（块均值≥0.5，无非等比拉伸），比较raw、固定3缩减后像素、保持原生3像素等效sigma=3/f。周长乘回网格比例并检查参考漂移，原生像素等效不代表物理计量真值。边界量化与网格原点是限制。
- E05-04 细节保留：已知幅度1/2/4/8像素、频率12/24/48的合成径向齿纹，记录平滑前后相对于无齿椭圆的周长增量；真实参考外轮廓高转角点距处理后边缘的距离只是几何代理，不是人工确认的生物学叶缘锯齿。不能把去除的全部细节都视为误差。
- E05-05 来源：对 Leaf Sheets 的可解码参考PNG提取连通域，以紧包围盒内二值像素的形状及尺寸进行精确SHA256指纹匹配。不根据文件名数字猜测归属；拒绝一对多及多叶共用同组件。单独脚本 scan_audit.py，默认单张扫描最大5000万像素以限制内存。匹配成功仅是候选扫描图身份，必须人工核对后才能用于统计；不能恢复植株身份或确认生物学独立性。
- E05-06 排序稳健性：全部E03阶段共同有效叶片、每标签至少10片、固定原始参考圆形度差异>0.02/0.05/0.10。按物种标签整组bootstrap，保留组内全部已观测叶片；标签重复抽样产生的权重乘积作用于不同标签对，排除自配对。2000次百分位区间、逐标签留一敏感性；不是独立物种对bootstrap，不是未知植株层级的总体推断。仅为给定叶片样本的标签重抽样敏感性区间。Crofton与OpenCV独立报告。

## 输出

`summary.json`, `controlled_topology.csv`, `controlled_audit.csv`, `controlled_summary.csv`, `order_sensitivity.csv`, `order_summary.csv`, `resolution_sensitivity.csv`, `resolution_summary.csv`, `synthetic_serration.csv`, `reference_turn_proxy.csv`, `rank_label_bootstrap.csv`, `rank_leave_one_species_out.csv`, `rank_fixed_pairs_px3.csv`, `issues.csv`。独立扫描审计输出 `scan_candidate_links.csv`, `sheet_audit.csv`, `summary.json`。

主程序覆盖门槛≥30片各有6个合格受控记录且无运行异常；返回 `REVIEW_REQUIRED` 或 `REVIEW_COVERAGE`，不自动认定创新。真实E03结果表已复现Crofton的1372组固定物种对，原始反转144/293/178、px3后29/38/37。像素实验及来源恢复尚未在真实ZIP运行。合成混合极性、完整E03→E05流程、扫描组件精确匹配和排名重抽样已测试。
