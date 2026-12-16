"""Optional separate source-sheet audit, no repeated E05 computation."""
import argparse,json,zipfile
from pathlib import Path
from e05 import sheet_audit, EXPECTED_BASE, EXPECTED_SALMA
from e03 import cohort,sha,NAME

def main():
    p=argparse.ArgumentParser();p.add_argument('--salma',type=Path,default=Path('data/raw/salma')/NAME);p.add_argument('--baseline',type=Path,default=Path('results/CS_V2_E02A_R_Lite/metrics.csv'));p.add_argument('--out',type=Path,required=True);p.add_argument('--max-pixels',type=int,default=50000000);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    sh=sha(a.salma);bh=sha(a.baseline)
    if sh!=EXPECTED_SALMA or bh!=EXPECTED_BASE:raise ValueError('frozen archive/baseline hash mismatch')
    base=cohort(a.baseline)
    with zipfile.ZipFile(a.salma) as z:n=sheet_audit(z,base,a.out,a.max_pixels)
    s=dict(status='AUDIT_ONLY_SCAN_CANDIDATES',unique_exact_shape_candidates=n,baseline_sha256=bh,salma_sha256=sh,max_sheet_pixels=a.max_pixels,warning='Exact component shape correspondence candidates only. Not validated scan or plant IDs. No inference.')
    (a.out/'summary.json').write_text(json.dumps(s,indent=2));print(s['status'],flush=True)
if __name__=='__main__':main()
