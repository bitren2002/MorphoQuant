#!/usr/bin/env python3
"""E08B: frozen, prediction-only contour stability score. Reference-relative labels only."""
import argparse, hashlib, json, ast, sys, zipfile, math
from pathlib import Path
import numpy as np
import pandas as pd
import cv2
from scipy.optimize import minimize
from scipy.special import expit
from skimage.measure import perimeter_crofton
from e02_compat import read_mask, classify
cv2.setNumThreads(1)
SEED=20261214
MAIN='salma benchmark dataset / main dataset'
STAGES=['raw','lcc','filled','px075','px15','px3']
FILES={
 'salma_stage':('results/MQ_E03_R_Lite/stage_metrics.csv','5a440a389e41270411207f4476adfd3244bf90938053305d2ac8e94a16c19dcf'),
 'efd_stage':('results/MQ_E04_Lite/stage_metrics.csv','ed4a1fcfdd9a2d87881874a5e3bd5343ff3f703e16594c863485b747bf7e2ffd'),
 'baseline':('results/CS_V2_E02A_R_Lite/metrics.csv','111f18f59578e03db3e266cb59d9dfd26421f47c29ae46e0d5fabeecba27b938'),
 'frame':('results/MQ_E04_Lite/frame_audit.csv','75eceb6ffb7a0b699518f45bebaeb2e67cee35039736e67ebb7c50628918ffce'),
 'efd_mech':('results/MQ_E04_Lite/mechanism_pairs.csv','6aa664f72b4bcbfd4e4fa1d0658972c92c5ad8383317cd107584df5e25e4112e'),
 'split':('results/MQ_E08_Lite/split.csv','c1a8296839a5345be8ed3f40bb165818e87ff5c5d5c39377ac8fcc692745a642')}
ARCHIVES={'SALMA':('data/raw/salma/SALMA Benchmark Dataset.zip','10f989b0813f67f67ab231966b42c9054242899859b46818824d76888ab21598'), 'EFD':('data/raw/efd/data.zip','09ee8857b22b711f2cde74dd716e48ec5370532eff4880118f31740f16e9450a')}
KEY=['dataset','key','method']
SCORES=['MMQA-T','MMQA-S','MMQA-TS','MMQA-F','S-after-T','compactness','small_area','early','late']
BASIC=['compactness','small_area','MMQA-T']; MULTI=BASIC+['MMQA-TS','early','late']

def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()

def verified(root, mapping):
 out={}
 for key,(p,expected) in mapping.items():
  p=root/p; actual=sha(p)
  if actual!=expected:raise ValueError(f'{key} SHA256 mismatch: {actual} != {expected}')
  out[key]=p
 return out

def load_tables(paths):
 frames=[]
 for ds,tag,n in [('SALMA','salma_stage',10095),('EFD','efd_stage',762)]:
  d=pd.read_csv(paths[tag]);d['dataset']=ds
  if ds=='EFD':d['method']='EFD_auto_Otsu';d['species']='not_used'
  if d.duplicated(KEY+['stage']).any():raise ValueError('duplicate stage key')
  raw=d[d.stage=='raw'].set_index(KEY).sort_index()
  if len(raw)!=n:raise ValueError('frozen cohort size mismatch')
  a=raw[['group','species','original_iou','ref_p_crofton','ref_p_cv']].copy()
  for st in STAGES:
   w=d[d.stage==st].set_index(KEY).reindex(raw.index)
   if w.pred_empty.isna().any():raise ValueError('missing stage')
   for c in ['pred_area','pred_p_crofton','pred_p_cv','pred_empty']:a[st+'_'+c]=w[c]
  a=a.reset_index();frames.append(a)
 d=pd.concat(frames,ignore_index=True)
 split=pd.read_csv(paths['split'])
 if split.duplicated(['key','method']).any():raise ValueError('duplicate split')
 d=d.merge(split[['key','method','split']],on=['key','method'],how='left',validate='one_to_one')
 d.loc[d.dataset=='EFD','split']='external'
 if d.split.isna().any():raise ValueError('missing E08 split')
 mech=pd.read_csv(paths['efd_mech']);d=d.merge(mech[['key','scan_label']],on='key',how='left',validate='many_to_one')
 if d.loc[d.dataset=='EFD','scan_label'].isna().any():raise ValueError('missing EFD scan group')
 if len(d)!=10857 or d.duplicated(KEY).any():raise ValueError('frozen key mismatch')
 return d

def features(d,est='crofton'):
 """Only prediction fields. No identifiers, references, or IoU used."""
 col=lambda st: d[st+'_pred_p_'+est].to_numpy(float)
 p=col('raw');ar=d.raw_pred_area.to_numpy(float)
 if not (np.isfinite(p).all() and (p>0).all() and (ar>0).all()):raise ValueError('invalid raw measurement')
 v={st:col(st) for st in STAGES}
 # Empty treated as zero perimeter (maximal drop); explicit flags remain in source table.
 if any(not np.isfinite(x).all() for x in v.values()):raise ValueError('invalid stage perimeter')
 f=pd.DataFrame({'MMQA-T':(p-v['filled'])/p,'MMQA-TS':(p-v['px15'])/p,
 'MMQA-F':np.mean([(p-v[s])/p for s in ['px075','px15','px3']],axis=0),
 'S-after-T':(v['filled']-v['px15'])/p,'compactness':1-4*np.pi*ar/p**2,'small_area':-np.log(ar),
 'early':(v['px075']-v['px15'])/p,'late':(v['px15']-v['px3'])/p})
 if 'pure_p_'+est in d:f['MMQA-S']=(p-d['pure_p_'+est].to_numpy(float))/p
 if not np.isfinite(f.to_numpy()).all():raise ValueError('nonfinite features')
 return f

def labels(d,est):
 r=d['ref_p_'+est].to_numpy(float);p=d['raw_pred_p_'+est].to_numpy(float)
 if not (np.isfinite(r).all() and (r>0).all()):raise ValueError('invalid reference perimeter')
 return 100*np.abs(p/r-1)

def pol(v):
 t=str(v).strip().lower()
 if t=='true':return 1
 if t=='false':return 0
 x=float(t)
 if not math.isfinite(x) or not x.is_integer():raise ValueError('bad polarity')
 return int(x)

def measure(a):
 c,_=cv2.findContours(a.astype('uint8'),cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE)
 return int(a.sum()),float(perimeter_crofton(a,directions=4)),float(sum(cv2.arcLength(x,True) for x in c))

def pure_measure(a):
 """Crop prediction alone, 12-pixel zero padding, native grid; no reference or topology processing."""
 x,y,w,h=cv2.boundingRect(a.astype('uint8'))
 if not w or not h:raise ValueError('empty raw mask')
 a=np.pad(a[y:y+h,x:x+w],12)
 raw=measure(a)
 s=cv2.GaussianBlur(a.astype('float32'),(0,0),sigmaX=1.5,sigmaY=1.5,borderType=cv2.BORDER_CONSTANT)>=.5
 return raw,measure(s)

def replay(d,paths,archives,out,limit):
 base=pd.read_csv(paths['baseline'],dtype={'pred_foreground':str})
 base=base[(base.dataset=='salma')&base.method.isin(['Otsu','FAMeLeS','SALMA'])].set_index(['key','method'])
 if not base.index.is_unique:raise ValueError('duplicate baseline key')
 fr=pd.read_csv(paths['frame'],dtype={'pred_foreground':str})
 fr=fr[fr.status=='documented_frame_supported'].set_index('key')
 if not fr.index.is_unique:raise ValueError('duplicate EFD frame key')
 rows=[];issues=[];selected=[]
 for ds in ARCHIVES:
  sub=d[d.dataset==ds]
  if limit:
   # Pick fixed hashed leaves, all associated methods; balance subgroups round robin.
   groups=[sorted(g.key.unique(),key=lambda x:hashlib.sha256(('E08B-smoke:'+x).encode()).hexdigest()) for _,g in sub.groupby('group')]
   keys=[]
   while len(keys)<limit and any(groups):
    for g in groups:
     if g and len(keys)<limit:keys.append(g.pop(0))
   sub=sub[sub.key.isin(keys)]
  selected.append(sub)
  with zipfile.ZipFile(archives[ds]) as z:
   if len(z.namelist())!=len(set(z.namelist())):raise ValueError('duplicate archive names')
   for i,r in enumerate(sub.itertuples(index=False),1):
    key=dict(dataset=ds,key=r.key,method=r.method)
    try:
     if ds=='SALMA':
      b=base.loc[(r.key,r.method)];name=b.prediction;shape=(int(b.height),int(b.width));expected=b.pred_foreground
      cl=classify(name,'salma')
      if cl is None or cl[0]!='pred' or ' / '.join(cl[1])!=r.key or cl[2]!=r.method:raise ValueError('prediction path mismatch')
     else:
      b=fr.loc[r.key];name=b.prediction;shape=tuple(ast.literal_eval(b.pred_shape));expected=b.pred_foreground
      # exact frozen E04 frame audit path; check basename, role, directory
      parts=Path(name).parts;stem=Path(name).stem.lower();group=r.group.lower()
      if stem!=r.key.split(' / ')[-1]+'_otsu' or 'binarized_images_'+group not in [p.lower() for p in parts]:raise ValueError('EFD prediction path mismatch')
     a,actual=read_mask(z,name)
     if a.shape!=shape or pol(actual)!=pol(expected):raise ValueError('shape/polarity mismatch')
     raw,pure=pure_measure(a)
     if not np.allclose(raw,[r.raw_pred_area,r.raw_pred_p_crofton,r.raw_pred_p_cv],rtol=1e-7,atol=1e-8):raise ValueError('raw measurement mismatch')
     rows.append(dict(**key,prediction=name,pure_area=pure[0],pure_p_crofton=pure[1],pure_p_cv=pure[2],pure_empty=int(pure[0]==0)))
    except Exception as e:issues.append(dict(**key,reason=str(e)))
    if i==1 or i%100==0 or i==len(sub):print(f'{ds} {i}/{len(sub)}; cumulative issues {len(issues)}',flush=True)
 pd.DataFrame(issues,columns=KEY+['reason']).to_csv(out/'issues.csv',index=False)
 pd.DataFrame(rows,columns=KEY+['prediction','pure_area','pure_p_crofton','pure_p_cv','pure_empty']).to_csv(out/'pure_smoothing.csv',index=False)
 selected=pd.concat(selected,ignore_index=True)
 if issues or len(rows)!=len(selected):raise ValueError(f'replay failed: {len(issues)} issues; see issues.csv; no partial-cohort scores')
 return selected.merge(pd.DataFrame(rows),on=KEY,validate='one_to_one')

def ranking(y,s):
 """Tie-aware ROC AUC and non-interpolated average precision, no sklearn."""
 y=np.asarray(y,bool);s=np.asarray(s,float);n=len(y);pos=int(y.sum());neg=n-pos
 if not n:return np.nan,np.nan
 auc=np.nan if not pos or not neg else (pd.Series(s).rank().to_numpy()[y].sum()-pos*(pos+1)/2)/(pos*neg)
 if not pos:return auc,np.nan
 ix=np.argsort(-s,kind='stable');z=s[ix];t=np.cumsum(y[ix]);ends=np.r_[np.flatnonzero(z[1:]!=z[:-1]),n-1];tp=t[ends];ap=np.sum(np.diff(np.r_[0,tp])*tp/(ends+1))/pos
 return float(auc),float(ap)

def fit_lr(x,y):
 x=np.asarray(x,float);y=np.asarray(y,float);mu=x.mean(axis=0);sd=x.std(axis=0);sd[sd<1e-12]=1.;z=(x-mu)/sd
 if len(np.unique(y))!=2:raise ValueError('LR training single class')
 def obj(w):
  q=z@w[:-1]+w[-1];p=expit(q);loss=np.mean(np.logaddexp(0,q)-y*q)+.005*np.dot(w[:-1],w[:-1]);grad=np.r_[z.T@(p-y)/len(y)+.01*w[:-1],np.mean(p-y)];return loss,grad
 res=minimize(obj,np.zeros(z.shape[1]+1),jac=True,method='L-BFGS-B',options={'maxiter':500,'ftol':1e-12,'gtol':1e-8})
 if not res.success:raise ValueError('LR optimization failed: '+str(res.message))
 w=res.x
 return lambda x:expit(((np.asarray(x,float)-mu)/sd)@w[:-1]+w[-1])

def threshold(y,s,minpos=5):
 y=np.asarray(y,bool);p=np.sort(np.asarray(s,float)[y]);n=len(p)
 return float(p[max(0,n-math.ceil(.9*n))]) if n>=minpos else np.nan

def screen(y,flag,err):
 y=np.asarray(y,bool);flag=np.asarray(flag,bool);tp=int((y&flag).sum());fp=int((~y&flag).sum());fn=int((y&~flag).sum());tn=int((~y&~flag).sum());n=len(y)
 div=lambda a,b:a/b if b else np.nan
 return dict(n=n,positives=tp+fn,tp=tp,fp=fp,fn=fn,tn=tn,flag_fraction=div(tp+fp,n),recall=div(tp,tp+fn),precision=div(tp,tp+fp),retained_risk=div(fn,fn+tn),retained_mean_error_pp=float(np.mean(err[~flag])) if (~flag).any() else np.nan)

def subsets(d,te):
 main=(d.dataset=='SALMA')&(d.group==MAIN)
 return {'heldout_species':te,'other_subsets':(d.dataset=='SALMA')&~main,'EFD':d.dataset=='EFD'}

def analyze(d,out):
 main=(d.dataset=='SALMA')&(d.group==MAIN);species=sorted(d.loc[main,'species'].unique());assert len(species)==64
 fixed=set(d.loc[d.split=='development','species']);assert len(fixed)==44
 allrank=[];allbudget=[];allthreshold=[];alllocal=[];allfew=[];allsplits=[];allpred=[]
 for repeat in range(5):
  trainlabels=fixed if repeat==0 else set(np.random.default_rng(SEED+repeat).choice(species,44,replace=False))
  tr=main&d.species.isin(trainlabels);te=main&~tr
  assert not set(d.loc[tr,'species'])&set(d.loc[te,'species'])
  allsplits.extend(dict(repeat=repeat,domain='SALMA',group_id=s,role='development' if s in trainlabels else 'heldout') for s in species)
  # CV is sensitivity for raw single-score rankings, not an additional optimized classifier.
  for est in ['crofton','cv']:
   f=features(d,est);err=labels(d,est);y=err>10
   scores={s:f[s].to_numpy() for s in SCORES if s in f}
   if est=='crofton':
    for name,cols in [('LR-Basic',BASIC),('LR-Multi',MULTI)]:scores[name]=fit_lr(f.loc[tr,cols],y[tr])(f[cols])
   for subset,mask in subsets(d,te).items():
    # Repeats only relevant to train-dependent rules on external cohorts. Keep all and label repeats.
    for method in ['ALL']+sorted(d.loc[mask,'method'].unique()):
     q=np.asarray(mask if method=='ALL' else mask&(d.method==method));ids=np.flatnonzero(q)
     if not len(ids):continue
     for name,s in scores.items():
      auc,ap=ranking(y[q],s[q]);meta=dict(repeat=repeat,estimator=est,subset=subset,method=method,score=name)
      allrank.append(dict(**meta,n=len(ids),positives=int(y[q].sum()),prevalence=float(y[q].mean()),roc_auc=auc,average_precision=ap))
      if est!='crofton':continue
      # Stable input key ordering breaks ties independent of reference; random expectation is prevalence.
      order=ids[np.argsort(-s[ids],kind='stable')]
      for b in [.1,.2,.3,.4,.5]:
       k=math.floor(b*len(ids));flag=np.isin(ids,order[:k]);cut=s[order[k-1]] if k else np.nan
       allbudget.append(dict(**meta,budget=b,selected=k,cutoff_tie_count=int(np.sum(s[ids]==cut)) if k else 0,random_expected_tp=k*y[q].mean(),**screen(y[q],flag,err[q])))
      # Pooled threshold vs method-specific thresholds, only from development labels.
      for mode in ['pooled','method_specific']:
       if mode=='method_specific' and (method=='ALL' or subset=='EFD'):continue
       cal=np.asarray(tr if mode=='pooled' else tr&(d.method==method));t=threshold(y[cal],s[cal]);
       if np.isfinite(t):allthreshold.append(dict(**meta,calibration=mode,threshold=t,cal_n=int(cal.sum()),cal_positives=int(y[cal].sum()),**screen(y[q],s[q]>=t,err[q])))
   if est=='crofton' and repeat==0:
    # Independent group partitions within EFD for local threshold simulations, not threshold optimization on test.
    ext=d.dataset=='EFD';groups=sorted(d.loc[ext,'scan_label'].unique());s=scores['MMQA-TS'];global_t=threshold(y[tr],s[tr]);
    for rep in range(10):
     perm=np.random.default_rng(SEED+100+rep).permutation(groups)
     for k in [20,40]:
      ca=np.asarray(ext&d.scan_label.isin(perm[:k]));ev=np.asarray(ext&~d.scan_label.isin(perm[:k]));assert not set(d.loc[ca,'scan_label'])&set(d.loc[ev,'scan_label'])
      t=threshold(y[ca],s[ca]);ncal=int(y[ca].sum());nev=int(y[ev].sum());
      base=dict(repeat=rep,cal_scan_groups=k,cal_n=int(ca.sum()),cal_positives=ncal,eval_scan_groups=len(groups)-k,eval_positives=nev)
      allsplits.extend(dict(repeat=rep,domain='EFD',group_id=g,role=f'EFD_cal_{k}' if g in perm[:k] else f'EFD_eval_{k}') for g in groups)
      allLocalBase=dict(**base,policy='source_pooled',threshold=global_t,status='descriptive_low_event_count' if nev<5 else 'evaluated')
      alllocal.append(dict(**allLocalBase,**screen(y[ev],s[ev]>=global_t,err[ev])))
      if np.isfinite(t):alllocal.append(dict(**base,policy='local',threshold=t,status='descriptive_low_event_count' if nev<5 else 'evaluated',**screen(y[ev],s[ev]>=t,err[ev])))
      else:alllocal.append(dict(**base,policy='local',threshold=np.nan,status='insufficient_calibration_positives',n=int(ev.sum()),positives=nev))
    # Few-label method-specific calibration: development species only, same fixed heldout test.
    # Draw a single leaf per selected species/method, then use 20 or 40 such species.
    # Same sampled leaf keys across methods; no label-dependent selection.
    for rep in range(10):
     rng=np.random.default_rng(SEED+200+rep);perm=rng.permutation(sorted(trainlabels))
     chosen={sp:rng.choice(sorted(d.loc[tr&(d.species==sp),'key'].unique())) for sp in perm}
     for k in [20,40]:
      chosen_keys={chosen[sp] for sp in perm[:k]}
      allsplits.extend(dict(repeat=rep,domain='SALMA_fewshot',group_id=key,role=f'cal_leaf_{k}') for key in sorted(chosen_keys))
      for method in sorted(d.loc[tr,'method'].unique()):
       ca=np.asarray(tr&d.key.isin(chosen_keys)&(d.method==method));ev=np.asarray(te&(d.method==method));assert not set(d.loc[ca,'key'])&set(d.loc[ev,'key'])
       t=threshold(y[ca],s[ca]);base=dict(repeat=rep,method=method,cal_leaf_budget=k,cal_n=int(ca.sum()),cal_positives=int(y[ca].sum()),eval_positives=int(y[ev].sum()))
       allfew.append(dict(**base,policy='source_pooled',threshold=global_t,status='evaluated',**screen(y[ev],s[ev]>=global_t,err[ev])))
       if np.isfinite(t):allfew.append(dict(**base,policy='few_label_method_specific',threshold=t,status='evaluated',**screen(y[ev],s[ev]>=t,err[ev])))
       else:allfew.append(dict(**base,policy='few_label_method_specific',threshold=np.nan,status='insufficient_calibration_positives',n=int(ev.sum()),positives=int(y[ev].sum())))
    pp=d[KEY+['group','species','scan_label','split']].copy();pp['error_pp']=err;pp['high_error']=y
    for name,s in scores.items():pp[name]=s
    allpred.append(pp)
 pd.DataFrame(allrank).to_csv(out/'ranking.csv',index=False)
 pd.DataFrame(allbudget).to_csv(out/'review_budget.csv',index=False)
 pd.DataFrame(allthreshold).to_csv(out/'threshold_screening.csv',index=False)
 pd.DataFrame(alllocal).to_csv(out/'local_calibration.csv',index=False)
 pd.DataFrame(allfew).to_csv(out/'method_fewshot_calibration.csv',index=False)
 pd.DataFrame(allsplits).to_csv(out/'group_splits.csv',index=False)
 pd.concat(allpred).to_csv(out/'per_pair_scores.csv',index=False)
 rank=pd.DataFrame(allrank);rank=rank[(rank.estimator=='crofton')&(rank.subset=='heldout_species')]
 rank.groupby(['method','score']).agg(repeats=('repeat','nunique'),auc_median=('roc_auc','median'),auc_min=('roc_auc','min'),auc_max=('roc_auc','max'),ap_median=('average_precision','median')).reset_index().to_csv(out/'repeat_summary.csv',index=False)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,default=Path('.'));ap.add_argument('--out',type=Path,default=Path('results/MQ_E08B_Lite'));ap.add_argument('--limit',type=int,default=0,help='Smoke: leaves per dataset; no statistical outputs');ap.add_argument('--table-only',action='store_true',help='Provisional analysis, no pure smoothing');a=ap.parse_args()
 if a.limit<0 or (a.limit and a.table_only):ap.error('invalid limit/table-only combination')
 a.out.mkdir(parents=True,exist_ok=False)
 summary=dict(status='FAILED',warning='Reference-relative retrospective evaluation, not physical truth or new prospective validation. Group resplits overlap, not independent replicates. No selection of score on external data. Screening does not correct measurements.')
 try:
  print('Verifying frozen input tables...',flush=True);paths=verified(a.root,FILES);d=load_tables(paths);summary['frozen_pairs']=len(d)
  summary['input_sha256']={k:v[1] for k,v in FILES.items()}
  if not a.table_only:
   print('Verifying original archive hashes...',flush=True);archives=verified(a.root,ARCHIVES);summary['archive_sha256']={k:v[1] for k,v in ARCHIVES.items()};d=replay(d,paths,archives,a.out,a.limit);summary['replayed_pairs']=len(d)
  else:summary['replayed_pairs']=0
  if a.limit:summary['status']='SMOKE_ONLY'
  else:
   analyze(d,a.out);summary['status']='TABLE_ONLY_PROVISIONAL' if a.table_only else 'REVIEW_REQUIRED';summary['group_repeats']=5;summary['local_calibration_repeats']=10
  summary['pairs_by_dataset']={k:int(v) for k,v in d.dataset.value_counts().items()};summary['pure_smoothing_available']=not a.table_only
 except Exception as e:summary['error']=str(e);raise
 finally:
  summary['versions']=dict(python=sys.version,numpy=np.__version__,pandas=pd.__version__,opencv=cv2.__version__);(a.out/'summary.json').write_text(json.dumps(summary,indent=2));print(summary['status'],flush=True)
if __name__=='__main__':main()
