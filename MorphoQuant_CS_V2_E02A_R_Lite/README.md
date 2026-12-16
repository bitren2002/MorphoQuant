# MorphoQuant CS-V2-E02A-R-Lite
修正原版目录识别，不改变形态测量公式、阈值、配对规则或前景极性规则。
- 跳过 __MACOSX、._ 文件及 .DS_Store。
- 将实际目录 FAMEeLeS 映射至 FAMeLeS，不重复计数。
- 分开报告主数据覆盖与外部覆盖；主数据达标且外部缺失时标记 MAIN_COVERAGE_MET_EXTERNAL_PENDING，非科研通过。
- 不覆盖旧结果。沿用已有 Conda 环境及已校验 SALMA ZIP，无需安装新依赖。

在 /mnt/2t/MorphoQuant 执行：
```
tar -xzf MorphoQuant_CS_V2_E02A_R_Lite.tar.gz
python MorphoQuant_CS_V2_E02A_R_Lite/selftest.py
python MorphoQuant_CS_V2_E02A_R_Lite/lite.py --root data/raw --out results/MQ_R_smoke --limit 20
cat results/MQ_R_smoke/summary.json
python MorphoQuant_CS_V2_E02A_R_Lite/lite.py --root data/raw --out results/CS_V2_E02A_R_Lite
cat results/CS_V2_E02A_R_Lite/summary.json
tar -czf MorphoQuant_CS_V2_E02A_R_Lite_results.tar.gz -C results CS_V2_E02A_R_Lite
```
冒烟测试仅验证基本读取，不用于覆盖率判定。若输出目录已存在，请换新目录。
真实库存路径重放：3674 个参考键，3672 个 FAMeLeS 候选键，3672 个精确对应参考键。原始ZIP掩码像素端到端测试仍需本机执行。
外部 EFD 数据可以暂不下载；主数据覆盖达标不意味着外部验证达标。保留原有数据筛选；不将人工掩码视为绝对物理真值，也不进行物种总体推断。
