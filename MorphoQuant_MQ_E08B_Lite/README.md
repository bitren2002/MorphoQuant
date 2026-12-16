# MorphoQuant MQ-E08B Lite

First Ubuntu, CPU only. Run from `/mnt/2t/MorphoQuant` using the existing `/mnt/2t/conda_envs/morphoquant` environment. No new downloads or model training. Do not overwrite previous output directories. This is an exploratory, retrospective method comparison, not a new independent prospective evaluation. The raw manual mask perimeter is the reference label, not a physical truth. No smoothing of the reference.

## Inputs (SHA256 locked to E02/E03/E04/E08 files)

- `data/raw/salma/SALMA Benchmark Dataset.zip`
- `data/raw/efd/data.zip`
- `results/CS_V2_E02A_R_Lite/metrics.csv`
- `results/MQ_E03_R_Lite/stage_metrics.csv`
- `results/MQ_E04_Lite/{stage_metrics,frame_audit,mechanism_pairs}.csv`
- `results/MQ_E08_Lite/split.csv`

The program checks exact hashes. No need to extract the data ZIPs. Previous result tables supply fixed-scale (not reference-dependent relative005) values. Only the missing pure smoothing operation requires opening the original prediction masks. No reference pixels are read. The published prediction path, shape, polarity and raw area/Crofton/OpenCV perimeter must replay successfully. The whole run stops on any replay failure; `issues.csv` retains reasons. Empty processed masks have perimeter zero, retained explicitly as a maximal signed drop; the original mask must be nonempty. All 10,857 pairs are retained for the complete analysis.

## Run

```bash
conda activate /mnt/2t/conda_envs/morphoquant
cd /mnt/2t/MorphoQuant
tar -xzf MorphoQuant_MQ_E08B_Lite.tar.gz
python MorphoQuant_MQ_E08B_Lite/selftest.py
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python -u MorphoQuant_MQ_E08B_Lite/e08b.py --out results/MQ_E08B_smoke --limit 5
cat results/MQ_E08B_smoke/summary.json
cat results/MQ_E08B_smoke/issues.csv
```

Smoke chooses five leaves per dataset, cycling subgroups; 15 SALMA method pairs and five EFD pairs. Required: `SMOKE_ONLY`, `replayed_pairs: 20`, no data rows in issues.csv. No statistical estimates from the smoke. If failure, send summary/issues; do not run full. The synthetic selftest deliberately changes a raw measurement once to test rejection.

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python -u MorphoQuant_MQ_E08B_Lite/e08b.py --out results/MQ_E08B_Lite
cat results/MQ_E08B_Lite/summary.json
cat results/MQ_E08B_Lite/issues.csv
cd /mnt/2t/MorphoQuant
tar -czf MorphoQuant_MQ_E08B_Lite_results.tar.gz -C results MQ_E08B_Lite
```

Expected status after full run: `REVIEW_REQUIRED`, 10,095 SALMA + 762 EFD pairs, all successfully replayed. Progress per 100 pairs. Real full runtime not benchmarked. An optional `--table-only` run (separate output) skips original ZIPs and omits MMQA-S; status `TABLE_ONLY_PROVISIONAL`, not a completed E08B ablation.

## Fixed methods

For prediction perimeter P0 and prediction area A, P_T is after largest component + hole fill, P_S is after Gaussian sigma=1.5 px directly on the original mask (threshold >=0.5), P_TS is after topology + Gaussian sigma=1.5 px. Pad prediction crop by 12 pixels with zero background for pure smoothing; no resampling. All drops are signed and normalized by P0. Scores rank high-to-low; no test reference information in scores. Fixed candidate methods (do not pick winners using the EFD dataset):

- MMQA-T = (P0-P_T)/P0
- MMQA-S = (P0-P_S)/P0 (pure smoothing, new pixel replay)
- MMQA-TS = (P0-P_TS)/P0 (original E08 score, primary candidate)
- MMQA-F = mean of three topology + smoothing drops at sigma 0.75, 1.5, 3 px (fixed weights)
- S-after-T = (P_T-P_TS)/P0 (diagnostic, not equivalent to pure smoothing)
- compactness = 1-4*pi*A/P0^2; small_area = -log(A); early/late = adjacent fixed-scale perimeter differences divided by P0.
- LR-Basic: compactness, small_area, MMQA-T; LR-Multi: plus MMQA-TS, early, late. Standardize on development set only; fixed L2 penalty (0.005 times squared weights in mean logistic loss), intercept unpenalized, SciPy optimizer. No new sklearn requirement; not identical regularization to the prior informal LR pilot.

Primary target: absolute relative error >10% against original raw manual Crofton perimeter. CV perimeter is sensitivity analysis for single scores with corresponding CV reference. No selecting only high-IoU samples for primary evaluation. IoU not an input. No learning of score weights. Feature invariance under altered reference measurements is tested. The masks were already published by their developers; no segmentation generalization claims.

## Fixed evaluation design

1. Five grouped evaluations of SALMA main data: repeat 0 exact E08 44 development/20 holdout species split, plus four fixed seeded 44/20 species splits. All methods and leaves with same species stay together in main data. Other subgroups and EFD are separately reported, not used to fit logistic regression or source thresholds. Other subgroups may share species with main data. Repeats overlap and are descriptive sensitivity, not independent replicates/CI.
2. ROC-AUC and non-interpolated AP (with prevalence), pooled and per method. Ranking ties handled explicitly. Review budgets 10/20/30/40/50%, floor count, deterministic frozen row order resolves cutoff ties (tie count reported); compare random expected true positives, recall, precision, remaining error and remaining risk. Marking a sample for review is not correction.
3. Threshold: lowest included positive order statistic that flags at least 90% of development positives; ties included. Pooled and method-specific source thresholds; no test labels for calibration. At least five calibration positives required (minimal operational guard, not sufficient for precise calibration).
4. Few-label calibration: fixed split, 10 seeded replicates, 20 or 40 development species, one randomly chosen shared leaf per species, method-specific thresholds; evaluate only original heldout species. Record actual labels and positives; compare pooled source threshold on the same heldout pairs.
5. EFD local calibration: 10 seeded partitions, 20 or 40 randomly chosen scan-source groups for calibration, all remaining groups evaluation; source threshold vs local threshold on the exact same evaluation subset. At least five calibration positives; otherwise record insufficient_calibration_positives without substituting a threshold. Fewer than five test positives marked descriptive. EFD only has nine positives overall: no robust local threshold claim. No group or error-based sampling. This simulation is not evidence of prospective transfer.

## Outputs

- `summary.json`, `issues.csv`, `pure_smoothing.csv` (actual new measurements, paths, empty flag)
- `ranking.csv` (all repeated evaluations), `repeat_summary.csv` (median/min/max across overlapping splits)
- `review_budget.csv` (matched budget metrics and random expectation), `threshold_screening.csv` (pooled/method calibration)
- `local_calibration.csv` (EFD calibration viability), `method_fewshot_calibration.csv` (SALMA small label calibration)
- `group_splits.csv` (group membership and sampled leaf keys), `per_pair_scores.csv` (repeat 0 Crofton scores and reference-relative labels)

Input hashes, exact earlier published results, and a synthetic ZIP replay test were checked in the development environment. Full real pixel replay is pending first-machine execution. Do not claim that higher score ranking accuracy implies better physical measurement or corrected contours. The original E08 score remains the primary candidate; all variants are exploratory.
