#!/usr/bin/env python3
"""Reproduce the post-hoc R2 precision check from frozen CSVs; no images needed.
Run from any directory: python R2/recompute_precision.py --archive-root /path/to/archive --out /new/path
Do not replace original E08B/R1 tables with rounded sensitivity results.
"""
import argparse, json, sys, platform
from pathlib import Path
import numpy as np, pandas as pd, scipy
sys.path.insert(0,str(Path(__file__).resolve().parent/'code'))
import audit as a
import e08b as e

def main():
 p=argparse.ArgumentParser(description=__doc__); p.add_argument('--archive-root',type=Path,default=Path('.')); p.add_argument('--out',type=Path,required=True); args=p.parse_args(); root=args.archive_root; out=args.out; out.mkdir(parents=True,exist_ok=False)
 paths={k:root/v for k,v in {'salma_stage':'E03-R/stage_metrics.csv','efd_stage':'E04/stage_metrics.csv','baseline':'E02A-R/metrics.csv','frame':'E04/frame_audit.csv','efd_mech':'E04/mechanism_pairs.csv','split':'E08/split.csv'}.items()}
 for k,v in paths.items(): assert e.sha(v)==e.FILES[k][1],k
 pure=root/'E08B/pure_smoothing.csv'; assert e.sha(pure)==a.EXTRA['pure'][1]
 old=e.load_tables(paths).merge(pd.read_csv(pure)[e.KEY+['pure_area','pure_p_crofton','pure_p_cv','pure_empty','prediction']],on=e.KEY,validate='one_to_one')
 stage=pd.read_csv(root/'R2/audit/stage_audit.csv',float_precision='round_trip'); assert len(stage)==65142 and not stage.duplicated(e.KEY+['stage']).any() and stage.within_tolerance.all(); assert len(old)==10857
 new=old.copy(); idx=pd.MultiIndex.from_frame(old[e.KEY]);
 for st in e.STAGES:
  v=stage[stage.stage==st].set_index(e.KEY).reindex(idx); assert len(v)==len(old) and v.prediction.notna().all()
  for field in a.FIELDS:
   assert np.allclose(old[st+'_'+field].to_numpy(float),v['old_'+field].to_numpy(float),rtol=a.RTOL,atol=a.ATOL),(st,field)
   if st!='raw': new[st+'_'+field]=v['new_'+field].to_numpy()
 orig=e.features; rows=[]
 for est in ['crofton','cv']:
  f=orig(old,est);g=orig(new,est);assert np.array_equal(e.labels(old,est),e.labels(new,est))
  for col in f:
   u=f[col].to_numpy();v=g[col].to_numpy();rows.append(dict(estimator=est,feature=col,n=len(u),exact=int(np.sum(u==v)),max_abs_delta=float(abs(u-v).max()),old_zero=int(np.sum(u==0)),new_zero=int(np.sum(v==0)),old_zero_to_nonzero=int(np.sum((u==0)&(v!=0))),mismatch_10dp=int(np.sum(np.round(u,10)!=np.round(v,10))),mismatch_11dp=int(np.sum(np.round(u,11)!=np.round(v,11)))))
 feats=pd.DataFrame(rows); feats.to_csv(out/'precision_features.csv',index=False); assert feats.mismatch_10dp.sum()==0 and feats.mismatch_11dp.sum()==0
 # The rounding convention is a post-hoc sensitivity analysis, not a modification of the primary study.
 e.features=lambda d,est='crofton':orig(d,est).round(10)
 dirs=[out/'rounded_historical',out/'rounded_prediction_only']
 for d,folder in zip([old,new],dirs): folder.mkdir();e.analyze(d,folder);a.r1_analysis(d,folder)
 comp=[];vs=[]
 for f in sorted(dirs[0].glob('*.csv')):
  comp+=a.compare_csv(f,dirs[1]/f.name,f.name);vs+=a.compare_csv(root/'R2/audit/frozen_table_reanalysis'/f.name,f,f.name)
 c=pd.DataFrame(comp);c.to_csv(out/'rounded_comparison.csv',index=False);v=pd.DataFrame(vs);v.to_csv(out/'rounded_vs_original.csv',index=False)
 report=[]
 for name in ['ranking.csv','r1_ranking.csv','repeat_summary.csv','review_budget.csv','threshold_screening.csv','local_calibration.csv','method_fewshot_calibration.csv']:
  x=pd.read_csv(root/'R2/audit/frozen_table_reanalysis'/name);y=pd.read_csv(dirs[0]/name);assert list(x.columns)==list(y.columns) and len(x)==len(y)
  for col in x.select_dtypes(include='number').columns:
   u=x[col].to_numpy();w=y[col].to_numpy();ok=np.isfinite(u)&np.isfinite(w);delta=np.abs(u[ok]-w[ok]);report.append(dict(file=name,column=col,n=len(u),max_abs_delta=float(delta.max()) if len(delta) else 0,rounded_3dp_mismatches=int(np.sum(~((np.round(u,3)==np.round(w,3))|(np.isnan(u)&np.isnan(w)))))))
 pd.DataFrame(report).to_csv(out/'reporting_precision_comparison.csv',index=False)
 s=dict(pairs=len(old),features=int(feats.n.sum()),mismatches_10dp=int(feats.mismatch_10dp.sum()),mismatches_11dp=int(feats.mismatch_11dp.sum()),rounded_downstream_mismatches=int(c.mismatch.sum()),files=int(c.file.nunique()),compared_cells=int(c.n.sum()),original_downstream_mismatches=int(pd.read_csv(root/'R2/audit/downstream_comparison.csv').mismatch.sum()),python=sys.version,numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,platform=platform.platform())
 (out/'precision_summary.json').write_text(json.dumps(s,indent=2));print(json.dumps(s,indent=2)); assert not c.mismatch.sum()
if __name__=='__main__':main()
