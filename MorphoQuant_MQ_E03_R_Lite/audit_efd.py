"""Separate external ZIP inventory. No scientific measurements, no auto approval."""
import argparse,json
from pathlib import Path
from e03 import efd_audit
p=argparse.ArgumentParser();p.add_argument('--efd',type=Path,default=Path('data/raw/efd/data.zip'));p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
print('Auditing external ZIP (no external morphometry)...',flush=True)
try:s=efd_audit(a.efd,a.out)
except Exception as e:s={'status':'audit_error','reason':str(e)}
(a.out/'summary.json').write_text(json.dumps(s,indent=2));print(json.dumps(s,indent=2),flush=True)
