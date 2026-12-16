import sys
from pathlib import Path
import numpy as np,pandas as pd
sys.path.insert(0,sys.argv[2])
from e08b import ranking,fit_lr,BASIC,MULTI,MAIN
base=Path(sys.argv[1]); root=base/'E08B'; out=Path(sys.argv[3]);out.mkdir(parents=True,exist_ok=True)
d=pd.read_csv(root/'per_pair_scores.csv'); chunks=[]
for ds,path in [('SALMA','E03-R'),('EFD','E04')]:
 a=pd.read_csv(base/path/'stage_metrics.csv');a=a[a.stage=='raw'].copy();a['dataset']=ds
 if ds=='EFD':a['method']='EFD_auto_Otsu'
 chunks.append(a[['dataset','key','method','pred_p_crofton','ref_p_crofton']])
d=d.merge(pd.concat(chunks),on=['dataset','key','method'],validate='one_to_one');assert len(d)==10857
signed=100*(d.pred_p_crofton/d.ref_p_crofton-1); assert np.allclose(abs(signed),d.error_pp,atol=1e-8)
y=d.high_error.to_numpy(bool); assert (y==(abs(signed)>10)).all()
main=(d.dataset=='SALMA')&(d.group==MAIN); other=(d.dataset=='SALMA')&~main; efd=d.dataset=='EFD';spl=pd.read_csv(root/'group_splits.csv');rows=[];directions=[];th=[];sub=[]
for r in range(5):
 z=spl[(spl.repeat==r)&(spl.domain=='SALMA')];dev=z[z.role=='development'].group_id;tr=main&d.species.isin(dev);te=main&~tr;assert len(dev)==44
 scores={k:d[k].to_numpy() for k in ['MMQA-S','MMQA-TS','MMQA-F','compactness']}
 for name,x in [('Area-dev',d.small_area.to_numpy()),('Perimeter-dev',np.log(d.pred_p_crofton.to_numpy()))]:
  orient=1 if ranking(y[tr],x[tr])[0]>=.5 else -1;scores[name]=orient*x;directions.append(dict(repeat=r,score=name,direction=orient,dev_auc=ranking(y[tr],orient*x[tr])[0]))
 for name,cols in [('LR-Basic',BASIC),('LR-Multi',MULTI),('LR-Basic+S',BASIC+['MMQA-S']),('LR-Multi+S',MULTI+['MMQA-S'])]:scores[name]=fit_lr(d.loc[tr,cols],y[tr])(d[cols])
 for cohort,q in [('Main',te),('Additional',other),('EFD',efd),('Low-contrast',other&d.group.str.contains('low-contrast',case=False,na=False)),('Diverse morphology',other&d.group.str.contains('diverse morphology',case=False,na=False))]:
  # actual group name inspect below
  if not q.any(): continue
  for name,s in scores.items():
   auc,ap=ranking(y[q],s[q]);rows.append(dict(repeat=r,cohort=cohort,score=name,n=int(q.sum()),positives=int(y[q].sum()),auc=auc,ap=ap))
  if cohort in ['Main','Additional','EFD']:
   for sign,sel in [('Over',signed>10),('Under',signed< -10)]:
    mask=q&(sel|~y);auc,ap=ranking(sel[mask],scores['MMQA-S'][mask]);sub.append(dict(repeat=r,cohort=cohort,direction=sign,positives=int((q&sel).sum()),controls=int((q&~y).sum()),auc=auc,ap=ap))
   for cutoff in [5,10,15,20]:
    yy=abs(signed[q])>cutoff;auc,ap=ranking(yy,scores['MMQA-S'][q]);th.append(dict(repeat=r,cohort=cohort,cutoff=cutoff,n=int(q.sum()),positives=int(yy.sum()),auc=auc,ap=ap))
for name,items in [('ranking',rows),('orientation',directions),('direction',sub),('threshold',th)]:pd.DataFrame(items).to_csv(out/(name+'.csv'),index=False)
a=pd.DataFrame(rows);print(d.group.unique());print(a[(a.repeat==0)&a.score.isin(['Area-dev','Perimeter-dev','LR-Basic+S','LR-Multi+S','MMQA-S','MMQA-TS'])].to_string(index=False));print(a[a.cohort=='Main'].groupby('score')[['auc','ap']].agg(['median','min','max']));print(pd.DataFrame(sub).query('repeat==0'));print(pd.DataFrame(th).query('repeat==0'))
