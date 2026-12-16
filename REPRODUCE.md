# Reproduce from original published masks (clean project root)
The exact original code directories are provided. Use source checksums and original versions; raw ZIPs must be acquired separately. Existing results must not be overwritten. To reproduce E08B/R2 without regenerating every prior stage, copy the byte-preserved CSVs from the full numerical archive into the following original result directories. The scripts enforce SHA256; validate files before using them.

| Full archive folder | Original project result folder |
|---|---|
| E02A-R | results/CS_V2_E02A_R_Lite |
| E03-R | results/MQ_E03_R_Lite |
| E04 | results/MQ_E04_Lite |
| E05 | results/MQ_E05_Lite |
| E05_Scan_Audit | results/MQ_E05_Scan_Audit |
| E08 | results/MQ_E08_Lite |
| E08B | results/MQ_E08B_Lite |

The alternative all-stage sequence (CPU only; run each selftest first) is:
```bash
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
# First keep EFD ZIP outside data/raw while executing SALMA-only E02/E03:
python MorphoQuant_CS_V2_E02A_R_Lite/lite.py --root data/raw --out results/CS_V2_E02A_R_Lite
python MorphoQuant_MQ_E03_R_Lite/e03.py --out results/MQ_E03_R_Lite
# Restore EFD ZIP to data/raw/efd/data.zip before continuing:
python MorphoQuant_MQ_E03_R_Lite/audit_efd.py --out results/MQ_EFD_R_Audit
python MorphoQuant_MQ_E04_Lite/e04.py --out results/MQ_E04_Lite
python MorphoQuant_MQ_E05_Lite/e05.py --out results/MQ_E05_Lite
python MorphoQuant_MQ_E05_Lite/scan_audit.py --out results/MQ_E05_Scan_Audit
python MorphoQuant_MQ_E08_Lite/e08.py --out results/MQ_E08_Lite
python MorphoQuant_MQ_E08B_Lite/e08b.py --out results/MQ_E08B_Lite
python MorphoQuant_MQ_E09C_R2_Audit/audit.py --out results/MQ_E09C_R2_Audit
```
Do not skip integrity checks if a regenerated CSV differs at byte level: compare scientific rows and record discrepancy; use frozen inputs for downstream experiments. R2 original audit may report DIFFERENCES_REVIEW_REQUIRED because unrounded ties change, not because raw stage differences exceed tolerance. The separate R2 post-hoc table replay documents this.
