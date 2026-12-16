#!/usr/bin/env python3
"""Exploratory table-only selector. No reference-derived deployment features."""
import argparse, hashlib, itertools, json, pathlib, tarfile
import numpy as np
import pandas as pd
STAGES=['raw','lcc','filled','px075','px15','px3']
FEATURES=['pred_area','pred_p_crofton','pred_p_cv','pred_c_crofton','pred_empty']
EXPECTED={'SALMA':10095,'EFD':762}
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''): h.update(b)
 return h.hexdigest()
def load(root, ds):
 folder='MQ_E03_R_Lite' if ds=='SALMA' else 'MQ_E04_Lite'
 path=root/'results'/folder/'stage_metrics.csv'
 if path.exists(): d=pd.read_csv(path); src=sha(path)
 else:
  a=root/f'MorphoQuant_{folder}_results.tar.gz'
  with tarfile.open(a) as t:
   m=[m for m in t.getmembers() if m.name.endswith('/stage_metrics.csv')]; assert len(m)==1
   b=t.extractfile(m[0]).read(); import io; d=pd.read_csv(io.BytesIO(b)); src=hashlib.sha256(b).hexdigest()
 if ds=='EFD': d['method']='EFD_auto_Otsu';d['species']='not_used'
 keys=['key','method']; assert not d.duplicated(keys+['stage']).any()
 raw=d[d.stage=='raw'].set_index(keys).sort_index(); assert len(raw)==EXPECTED[ds]
 w={s:d[d.stage==s].set_index(keys).reindex(raw.index) for s in STAGES}
 for s in STAGES: assert w[s].pred_empty.notna().all()
 # Separate predictor arrays from evaluation labels. Relative005 excluded (reference-dependent sigma).
 P=np.column_stack([w[s].pred_p_crofton for s in STAGES]); A=np.column_stack([w[s].pred_area for s in STAGES]); C=np.column_stack([w[s].pred_p_cv for s in STAGES]); E=np.column_stack([w[s].pred_empty for s in STAGES]); valid=(P>0)&(A>0)&(C>0)&(E==0)&np.isfinite(P)&np.isfinite(A)&np.isfinite(C)
 assert valid[:,0].all(); R=raw.ref_p_crofton.to_numpy(float); RC=raw.ref_p_cv.to_numpy(float); RA=raw.ref_area.to_numpy(float); assert (R>0).all() and (RC>0).all() and (RA>0).all()
 meta=raw.reset_index()[['key','method','group','species','original_iou']];meta['dataset']=ds
 return dict(meta=meta,P=P,A=A,C=C,valid=valid,R=R,RC=RC,RA=RA,sha256=src)
def predictor(d):
 p,a,v=d['P'],d['A'],d['valid']; den=p[:,0]; safe=np.divide(p[:,0]-p[:,4],den); early=np.divide(p[:,3]-p[:,4],den); late=np.divide(p[:,4]-p[:,5],den); topo=np.divide(p[:,0]-p[:,2],den)
 # A change is not proof of error. All features use prediction only.
 score=np.where(v[:,4],safe,0.)
 return dict(drop15=score,compactness=1-4*np.pi*a[:,0]/den**2,small_area=-np.log(a[:,0]),early=np.where(v[:,3]&v[:,4],early,0),late=np.where(v[:,4]&v[:,5],late,0),topo=np.where(v[:,2],topo,0),area=np.abs(a/a[:,[0]]-1))
def rule(d,f,params):
 lo,hi,guard=params; score=f['drop15']; chosen=np.where(score>=hi,5,np.where(score>=lo,4,0));
 # Fall back to raw if requested processed candidate is invalid or changes area too much.
 i=np.arange(len(chosen)); return np.where(d['valid'][i,chosen] & (f['area'][i,chosen]<=guard),chosen,0)
def loss(d,sel,metric='P'):
 return np.abs(d[metric][np.arange(len(sel)),sel]/d['R' if metric=='P' else 'RC']-1)*100
def fixed(d,j): return np.where(d['valid'][:,j],j,0)
def auc(y,s):
 y=np.asarray(y,bool); n=y.sum(); m=len(y)-n
 if not n or not m:return None
 r=pd.Series(s).rank().to_numpy(); return float((r[y].sum()-n*(n+1)/2)/(n*m))
def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--root',type=pathlib.Path,default=pathlib.Path('.'));ap.add_argument('--out',type=pathlib.Path,default=pathlib.Path('results/MQ_E08_Lite'));args=ap.parse_args();out=args.out;out.mkdir(parents=True,exist_ok=True)
 ds={k:load(args.root,k) for k in EXPECTED}; fs={k:predictor(d) for k,d in ds.items()}; d=ds['SALMA']; f=fs['SALMA']; meta=d['meta']; main=meta.group.str.endswith('/ main dataset').to_numpy(); labels=sorted(meta.loc[main,'species'].unique(),key=lambda x:hashlib.sha256(('MQ-E08-v1:'+x).encode()).hexdigest()); trainlabels=set(labels[:int(.7*len(labels))]); tr=main&meta.species.isin(trainlabels).to_numpy();te=main&~tr; assert not set(meta.loc[tr,'species'])&set(meta.loc[te,'species'])
 # One grouped split; previous E03/E04 already observed, not confirmatory.
 grid=[]
 for lo,hi,g in itertools.product([.01,.02,.04,.06,.08,.10],[.04,.08,.12,.16,.20,1.0],[.005,.01,.02]):
  if hi<lo:continue
  s=rule(d,f,(lo,hi,g)); l=loss(d,s); obj=np.mean([l[tr&(meta.method==m).to_numpy()].mean() for m in sorted(meta.method.unique())]);grid.append((obj,lo,hi,g))
 grid.sort(); best=grid[0]; params=tuple(best[1:]);pd.DataFrame(grid,columns=['train_macro_mae_pp','lo','hi','max_area_drift']).to_csv(out/'calibration_grid.csv',index=False)
 rows=[]; risk=[]; predictions=[]; screening=[]; thresholds={}; train_y=loss(d,fixed(d,0))>10
 for feature in ['drop15','compactness','small_area','early','late','topo']:
  thresholds[feature]=float(np.quantile(f[feature][tr&train_y],.10,method='lower'))
 split=meta[['key','species','method']].copy();split['split']=np.where(tr,'development',np.where(te,'heldout_species','other_subsets'));split.to_csv(out/'split.csv',index=False)
 for name,x in ds.items():
  m=x['meta']; z=fs[name]; n=len(m); idx=np.arange(n); sel=rule(x,z,params); L=np.abs(x['P']/x['R'][:,None]-1)*100; L[~x['valid']]=np.inf; oracle=L.argmin(axis=1)
  choices={s:fixed(x,j) for j,s in enumerate(STAGES)};choices['px3_same_guard']=np.where(x['valid'][:,5] & (z['area'][:,5]<=params[2]),5,0);choices['adaptive']=sel;choices['oracle_NOT_DEPLOYABLE']=oracle
  sets={'all_EFD':np.ones(n,bool)} if name=='EFD' else {'development':tr,'heldout_species':te,'other_subsets':~main}
  for subset,mask in sets.items():
   for method in ['ALL']+sorted(m.method.unique()):
    base=mask if method=='ALL' else mask&(m.method==method).to_numpy()
    for cohort,q in [('all',base),('iou98_posthoc',base&(m.original_iou.to_numpy()>=.98))]:
     if not q.any():continue
     rawloss=loss(x,choices['raw']);
     for tag,s in choices.items():
      l=loss(x,s); cv=loss(x,s,'C'); aa=np.abs(x['A'][idx,s]/x['RA']-1)*100; cc=4*np.pi*x['A'][idx,s]/x['P'][idx,s]**2; rr=4*np.pi*x['RA']/x['R']**2; circ=np.abs(cc/rr-1)*100
      rows.append(dict(dataset=name,subset=subset,method=method,cohort=cohort,policy=tag,n=int(q.sum()),mean_abs_pp=l[q].mean(),median_abs_pp=np.median(l[q]),p90_abs_pp=np.quantile(l[q],.9),risk_gt10=(l[q]>10).mean(),improved=(l[q]<rawloss[q]-1e-9).mean(),worsened=(l[q]>rawloss[q]+1e-9).mean(),median_area_error_pp=np.median(aa[q]),median_circularity_error_pp=np.median(circ[q]),median_cv_error_pp=np.median(cv[q]),raw_fraction=(s[q]==0).mean()))
     for feature in thresholds:
      y=rawloss[q]>10; flag=z[feature][q]>=thresholds[feature]; tp=int((y&flag).sum()); fp=int((~y&flag).sum()); fn=int((y&~flag).sum()); tn=int((~y&~flag).sum()); screening.append(dict(dataset=name,subset=subset,method=method,cohort=cohort,feature=feature,threshold=thresholds[feature],n=int(q.sum()),tp=tp,fp=fp,fn=fn,tn=tn,flagged_fraction=flag.mean(),sensitivity=tp/(tp+fn) if tp+fn else None,retained_risk=fn/(fn+tn) if fn+tn else None))
      risk.append(dict(dataset=name,subset=subset,method=method,cohort=cohort,feature=feature,n=int(q.sum()),positives=int((rawloss[q]>10).sum()),auc=auc(rawloss[q]>10,z[feature][q])))
  p=m.copy();p['selected_stage']=np.array(STAGES)[sel];p['oracle_stage']=np.array(STAGES)[oracle];p['raw_abs_error_pp']=loss(x,choices['raw']);p['adaptive_abs_error_pp']=loss(x,sel);p['oracle_abs_error_pp']=loss(x,oracle);p['drop15']=z['drop15'];p['selected_area_drift']=z['area'][idx,sel];predictions.append(p)
 pd.DataFrame(rows).to_csv(out/'policy_summary.csv',index=False);pd.DataFrame(risk).to_csv(out/'risk_summary.csv',index=False);pd.DataFrame(screening).to_csv(out/'risk_screening.csv',index=False);pd.concat(predictions).to_csv(out/'per_pair.csv',index=False)
 summary=dict(status='EXPLORATORY_REVIEW',input_hashes={k:v['sha256'] for k,v in ds.items()},n_development_species=len(trainlabels),n_heldout_species=len(labels)-len(trainlabels),n_development_pairs=int(tr.sum()),n_heldout_pairs=int(te.sum()),selected_params={'lo':params[0],'hi':params[1],'max_area_drift':params[2]},warning='All evaluation uses RAW reference, not co-smoothed reference. Previous datasets already examined; grouped split and external replay are exploratory, not independent confirmation. No test references in rule. Candidate stages include topology operations; not pure Gaussian smoothing. Relative scale excluded.')
 (out/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
