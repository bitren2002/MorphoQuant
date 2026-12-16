# MorphoQuant v1.0.0

Companion implementation for **Reference-Free Screening of Leaf Perimeter Measurement Errors Using Contour Smoothing Sensitivity** (research reproducibility package, R2). This project is a retrospective risk-screening study on 10,857 published prediction/reference pairs (10,095 SALMA and 762 LeafContourEFD). MMQA-S measures the signed relative change in digital perimeter after Gaussian smoothing. It prioritises review, not automatic correction, and is especially informative for overestimation. No raw images, masks, models or third-party software distributions are included.

## Authors
Zhimin Ren and Yi Bao. Department of Intelligent Manufacturing, Changzhou Vocational Institute of Textile and Garment, Changzhou 213164, China. Zhimin Ren is the corresponding author of the accompanying manuscript.

## Install and quick test
Use Python 3.11 (original run: 3.11.18). In a fresh environment use `python -m pip install -r requirements.txt`. Do not reinstall in the existing working environment. CPU only. `python demo_mmqa_s.py` runs a synthetic example. The original experiment directory names, Python files, dependency lists and development-time validation records are retained. Current instructions are consolidated in [REPRODUCE.md](REPRODUCE.md); obsolete and duplicate subdirectory READMEs have been omitted.

## Public aggregate data
The aggregate derived data and reproducibility audit are deposited on Zenodo (CC BY 4.0): **[MorphoQuant dataset, version v1](https://doi.org/10.5281/zenodo.25291292)**. Cite this fixed data-version DOI, `10.5281/zenodo.25291292`, when referring to the results accompanying the R2 manuscript. The archive `MorphoQuant_Zenodo_Aggregate_v1.0.0.zip` contains 66 research CSV tables and three experiment summaries, but no individual leaf identifiers, original masks or trained models. It supports inspection of the aggregate results, not complete per-pair ranking or raw-mask reproduction. The full numerical Online Resource 2 archive is a separate asset and is not included in this public deposit.

## Two levels of reproduction
1. **Tables only:** obtain the complete Online Resource 2 archive after permission/rights approval. Extract it to a separate folder `FULL_DATA`. Run:
```
python R1/recompute.py FULL_DATA MorphoQuant_MQ_E08B_Lite reproduced/R1
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python R2/recompute_precision.py --archive-root FULL_DATA --out reproduced/R2_precision
```
The first replays the R1 additional checks. The second compares historical and prediction-only stages after common post-hoc feature precision (10 decimals), from 65,142 stage rows. These are numerical checks, not a new raw-mask run. Preserve primary unrounded E08B and R1 data. Aggregated statistics support result inspection but do not reproduce individual rankings or hash-locked runs; the full numerical archive is required for those checks. `R2/code/` preserves original import layout for the table script.
2. **Raw masks:** download the original ZIPs from DATA_SOURCES.md, verify hashes, and follow REPRODUCE.md. All historical programs keep original experiment names; use a clean project root. Never bypass hash checks; never replace primary results with rounded outputs. No automatic training or download is necessary for table checks. The command examples use a Bash-compatible shell; Windows users can use WSL or Git Bash with a compatible Python environment.

## Repository map
- `MorphoQuant_CS_V2_E02A_R_Lite/`: matching, inventory, baseline trait measurement.
- `MorphoQuant_MQ_E03_R_Lite/`, `MorphoQuant_MQ_E04_Lite/`: SALMA and EFD diagnostics.
- `MorphoQuant_MQ_E05_Lite/`: controlled perturbation, order, grid and scan-candidate checks.
- `historical_E06/`: historical evidence-builder retained for provenance; its original frozen input archives are not bundled. It is not the final R2 analysis pipeline.
- `MorphoQuant_MQ_E08_Lite/`: historical exploratory adaptive pilot, not primary evidence.
- `MorphoQuant_MQ_E08B_Lite/`: primary screening, comparison, budget and calibration.
- `MorphoQuant_MQ_E09C_R2_Audit/`: original six-stage audit; `R1/`, `R2/`: additional table-level checks.
- `provenance/`: code recovery evidence and environment; `MANIFEST.sha256`: integrity list.

## Citation and availability
The original data sources, version identifiers and checksums are documented in [DATA_SOURCES.md](DATA_SOURCES.md). See [REPRODUCE.md](REPRODUCE.md) for the original experiment sequence and [RELEASE_VALIDATION.md](RELEASE_VALIDATION.md) for verification results and limitations.

The public data-version DOI is given above. Software citation metadata is provided in [CITATION.cff](CITATION.cff). The software repository is [bitren2002/MorphoQuant](https://github.com/bitren2002/MorphoQuant). The original software is licensed under the [MIT License](LICENSE); see [licensing and data attribution](LICENSING.md) for scope. The dataset DOI above is not a software DOI. A separate software-version DOI will be added when the v1.0.0 release is archived.
