# Data sources and provenance
This work reanalyses published segmentation masks. It does not train or distribute upstream segmentation models, or claim independently measured physical perimeters.

| Dataset | Version / access | Original archive SHA256 (recorded on Ubuntu) | Rights review |
|---|---|---|---|
| SALMA v1.0 | https://doi.org/10.5281/zenodo.18090525 ; `data/raw/salma/SALMA Benchmark Dataset.zip` | `10f989b0813f67f67ab231966b42c9054242899859b46818824d76888ab21598` | Earlier project record reports CC BY 4.0. Exact record Rights and file-level terms could not be reopened on 2026-12-14; confirm before public deposit. Official MD5 reported: `1362e7edecc4b4e5dd564e0e5cb6550c`. |
| LeafContourEFD | https://doi.org/10.5061/dryad.6t1g1jxdh ; 2026-04-28 version; `data/raw/efd/data.zip` | `09ee8857b22b711f2cde74dd716e48ec5370532eff4880118f31740f16e9450a` | Dryad dataset landing page verified; Dryad data reuse policy CC0, https://v3.datadryad.org/help/guides/reuse. Cite the original creators. |
| Both et al. | https://doi.org/10.5281/zenodo.3780391 ; source subset used by SALMA | Not independently downloaded | Preserve attribution and verify source-specific conditions. |

Data credit: Shabanov, Deslippe and Lensen (SALMA); Konrai, Ito, Sunayama, Omura, Isagi, Kitajima and Onoda (LeafContourEFD); Both, Paine and Bongalov (material reused within SALMA). SALMA README confirms that the Diverse Morphology Dataset includes material from Both et al. Original images, masks, trained weights, embedded diagnostic panels and upstream metadata dumps are excluded from these new archives. Original-data hashes are recorded values; the raw ZIPs were not available in the release preparation environment. Sample-level numerical records in the full package retain source-relative identifiers and archive member names for exact hash-locked reproduction; these are not in the aggregate candidate. Review these identifiers and rights before any public or journal supplementary distribution.
