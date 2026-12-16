# MQ-E08 Lite — exploratory table-only pilot

Run from `/mnt/2t/MorphoQuant` in the existing morphoquant environment:

```bash
python MorphoQuant_MQ_E08_Lite/e08.py --out results/MQ_E08_Lite
```

Reads `results/MQ_E03_R_Lite/stage_metrics.csv` and `results/MQ_E04_Lite/stage_metrics.csv` (or matching result archives in project root). No images, new dependencies or model training. Expected rows: 10,095 and 762 raw mask pairs. Compare input hashes in summary.json with frozen E06 records. No changes to earlier results.

Endpoint: absolute relative difference from original unprocessed reference, in percentage points. Do not confuse with E03's co-processed-reference discrepancies. The candidate stages raw/lcc/filled/px075/px15/px3 include topology operations. Relative005 excluded because the stored sigma uses reference area. Empty candidates fall back to raw for fixed policies. Adaptive rule uses only predicted masks' stored area and perimeter; its thresholds are calibrated on 44 main-dataset species, evaluated on 20 disjoint species labels. All previous datasets were already inspected; no claim of prospective independent validation. Other subsets may overlap species. EFD is an exploratory transfer check. No test-time IoU or reference enters selection; IoU>=.98 is an evaluation-only subgroup. Oracle is non-deployable.

Risk screen: score (P_raw-P_px15)/P_raw, including topology operations; label raw perimeter deviation >10%, thresholds from development positives at 10th percentile. Compare compactness, size, topology and incremental scale scores. Thresholds are exploratory and not safety guarantees. AUC based on ranks; sample rows are correlated. No confidence intervals or biological inference claimed.

Output: summary.json, calibration_grid.csv, split.csv, policy_summary.csv, per_pair.csv, risk_summary.csv, risk_screening.csv. The code does not modify raw images or masks. This is a table-level proof of concept, not a production tool.
