#!/usr/bin/env python3
"""R2: audit prediction-only fixed-scale stages against frozen paired-crop measurements.
No reference image is read. Reference labels are used only in downstream evaluation.
"""
import argparse, ast, hashlib, json, math, sys, zipfile, platform
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import scipy, skimage, PIL
from scipy.ndimage import binary_fill_holes
import e08b as e

PAD=14
SCALES={'px075':.75,'px15':1.5,'px3':3.0}
RTOL=1e-12; ATOL=1e-8
FIELDS=['pred_area','pred_p_crofton','pred_p_cv','pred_empty']
EXTRA={
 'pure':('pure_smoothing.csv','a33d75090b54b94c473fd75c671b5f12342dc6822f162ade881040f530d7a2e6'),
 'ranking':('ranking.csv','6730565cb10ffc983505819a6d818d3bf2979c3a242cae802bd0eab1de9d7ede'),
 'per_pair_scores':('per_pair_scores.csv','21faf1bfa06823f986b4c47c576a7d478d96ce39bbc2d3660387f7cd7be1d32c'),
 'group_splits':('group_splits.csv','ef748d9bc60d831db85524a8d493c3010f28b3e0dcbc361ee2fdac1cac9fdd83'),
 'review_budget':('review_budget.csv','e7ad2af1164055bfaef904cc413fde89ababe9558c0e4d8dd55b54009dc0c244'),
 'threshold_screening':('threshold_screening.csv','3e6e131210d6fff18ee338f6afbdd395dbfe7d55228a8e13e0485789f6a8f0cf'),
 'local_calibration':('local_calibration.csv','a40edbee7f0a0ef8c2bfbfa1bbccebc616881bd2f958c76883e140cd54626da2'),
 'method_fewshot_calibration':('method_fewshot_calibration.csv','80176a552774c6372f94e690f6d83b5bb36fe74fe044d242315d3a75e139e5c0'),
 'repeat_summary':('repeat_summary.csv','4eabd65640f01fd94b47a5569546ee511deea08881d0b120ac19f37651801b70')}
EXTRA={k:('results/MQ_E08B_Lite/'+v[0],v[1]) for k,v in EXTRA.items()}


def fixed_measure(a, pad=PAD, crop=True):
    """Same operations/order as historical E03/E04; only crop/pad policy differs."""
    if a.ndim!=2 or not a.any(): raise ValueError('empty or invalid raw prediction')
    if crop:
        x,y,w,h=cv2.boundingRect(a.astype('uint8'))
        a=a[y:y+h,x:x+w]
    a=np.pad(a,pad).astype(bool,copy=False)
    n,lab,stats,_=cv2.connectedComponentsWithStats(a.astype('uint8'),connectivity=8)
    if n<=1: raise ValueError('empty foreground')
    lcc=lab==1+int(np.argmax(stats[1:,cv2.CC_STAT_AREA]))
    filled=binary_fill_holes(lcc)
    def measured(mask):
        ar,pc,pv=e.measure(mask)
        return (ar,pc,pv,int(ar==0))
    result={'raw':measured(a),'lcc':measured(lcc),'filled':measured(filled)}
    for name,sigma in SCALES.items():
        sm=cv2.GaussianBlur(filled.astype('float32'),(0,0),sigmaX=sigma,sigmaY=sigma,borderType=cv2.BORDER_CONSTANT)>=.5
        result[name]=measured(sm)
    return result


def compare_stage(old,new):
    old=np.asarray(old,float);new=np.asarray(new,float)
    if not np.isfinite(old).all() or not np.isfinite(new).all(): raise ValueError('nonfinite stage measurement')
    equal=old==new
    close=equal.copy();close[1:3]=np.isclose(old[1:3],new[1:3],rtol=RTOL,atol=ATOL)
    return bool(equal.all()),bool(close.all())


def load_frozen(root):
    paths=e.verified(root,e.FILES);extra=e.verified(root,EXTRA)
    d=e.load_tables(paths)
    pure=pd.read_csv(extra['pure'])
    if pure.duplicated(e.KEY).any() or len(pure)!=len(d):raise ValueError('frozen pure cohort mismatch')
    d=d.merge(pure[e.KEY+['pure_area','pure_p_crofton','pure_p_cv','pure_empty','prediction']],on=e.KEY,validate='one_to_one')
    if len(d)!=10857:raise ValueError('frozen cohort mismatch after pure join')
    if not (d.pure_empty==(d.pure_area==0)).all():raise ValueError('inconsistent pure empty flag')
    return d,paths,extra


def selected_cohort(d,limit):
    if not limit:return d.copy()
    selected=[]
    for ds in e.ARCHIVES:
        sub=d[d.dataset==ds]
        groups=[sorted(g.key.unique(),key=lambda x:hashlib.sha256(('E08B-smoke:'+x).encode()).hexdigest()) for _,g in sub.groupby('group')]
        keys=[]
        while len(keys)<limit and any(groups):
            for g in groups:
                if g and len(keys)<limit:keys.append(g.pop(0))
        selected.append(sub[sub.key.isin(keys)])
    return pd.concat(selected,ignore_index=True)


def replay(d,paths,archives,out):
    base=pd.read_csv(paths['baseline'],dtype={'pred_foreground':str})
    base=base[(base.dataset=='salma')&base.method.isin(['Otsu','FAMeLeS','SALMA'])].set_index(['key','method'])
    fr=pd.read_csv(paths['frame'],dtype={'pred_foreground':str});fr=fr[fr.status=='documented_frame_supported'].set_index('key')
    if not base.index.is_unique or not fr.index.is_unique:raise ValueError('duplicate path key')
    rows=[];issues=[];new=d.copy()
    for ds in e.ARCHIVES:
        sub=d[d.dataset==ds]
        with zipfile.ZipFile(archives[ds]) as z:
            if len(z.namelist())!=len(set(z.namelist())):raise ValueError('duplicate ZIP names')
            for i,(idx,r) in enumerate(sub.iterrows(),1):
                key={k:r[k] for k in e.KEY}
                try:
                    if ds=='SALMA':
                        b=base.loc[(r.key,r.method)];name=b.prediction;shape=(int(b.height),int(b.width));expected=b.pred_foreground
                        cl=e.classify(name,'salma')
                        if cl is None or cl[0]!='pred' or ' / '.join(cl[1])!=r.key or cl[2]!=r.method:raise ValueError('SALMA prediction path mismatch')
                    else:
                        b=fr.loc[r.key];name=b.prediction;shape=tuple(ast.literal_eval(b.pred_shape));expected=b.pred_foreground
                        if Path(name).stem.lower()!=r.key.split(' / ')[-1]+'_otsu' or 'binarized_images_'+r.group.lower() not in [p.lower() for p in Path(name).parts]:raise ValueError('EFD prediction path mismatch')
                    if name!=r.prediction:raise ValueError('prediction path differs from frozen E08B')
                    a,actual=e.read_mask(z,name)
                    if a.shape!=shape or e.pol(actual)!=e.pol(expected):raise ValueError('shape/polarity mismatch')
                    vals=fixed_measure(a)
                    for st,v in vals.items():
                        old=[r[st+'_'+f] for f in FIELDS];exact,close=compare_stage(old,v)
                        row=dict(**key,stage=st,prediction=name,exact=exact,within_tolerance=close)
                        for field,o,n in zip(FIELDS,old,v):
                            row['old_'+field]=o;row['new_'+field]=n;row['delta_'+field]=float(n)-float(o)
                        rows.append(row)
                        # Keep original raw anchor and frozen pure score/labels. Audit raw separately.
                        if st=='raw':
                            if not close:raise ValueError('raw anchor mismatch beyond tolerance')
                        else:
                            for f,n in zip(FIELDS,v):new.at[idx,st+'_'+f]=n
                except Exception as exc:issues.append(dict(**key,reason=str(exc)))
                if i==1 or i%100==0 or i==len(sub):print(f'{ds} {i}/{len(sub)}; issues={len(issues)}',flush=True)
    pd.DataFrame(issues,columns=e.KEY+['reason']).to_csv(out/'issues.csv',index=False)
    audit=pd.DataFrame(rows);audit.to_csv(out/'stage_audit.csv',index=False)
    if issues or len(audit)!=len(d)*6:raise ValueError('incomplete replay; see issues.csv; no partial-cohort inference')
    audit[~audit.within_tolerance].to_csv(out/'stage_mismatches.csv',index=False)
    summary=[]
    for (ds,st),q in audit.groupby(['dataset','stage']):
        summary.append(dict(dataset=ds,stage=st,n=len(q),exact=int(q.exact.sum()),within_tolerance=int(q.within_tolerance.sum()),mismatch=int((~q.within_tolerance).sum()),**{'max_abs_delta_'+f:float(q['delta_'+f].abs().max()) for f in FIELDS}))
    pd.DataFrame(summary).to_csv(out/'stage_summary.csv',index=False)
    return new,audit


def feature_compare(old,new,out):
    rows=[];detail=[]
    for est in ['crofton','cv']:
        f=e.features(old,est);g=e.features(new,est)
        if not np.array_equal(e.labels(old,est),e.labels(new,est)):raise ValueError('labels changed unexpectedly')
        for name in f:
            a=f[name].to_numpy();b=g[name].to_numpy();delta=b-a;close=np.isclose(a,b,rtol=RTOL,atol=ATOL)
            for ds,idx in old.groupby('dataset').groups.items():
                ix=old.index.get_indexer(idx)
                rows.append(dict(dataset=ds,estimator=est,score=name,n=len(ix),exact=int((delta[ix]==0).sum()),within_tolerance=int(close[ix].sum()),max_abs_delta=float(np.abs(delta[ix]).max())))
            for i in np.flatnonzero(~close):detail.append(dict(**old.iloc[i][e.KEY].to_dict(),estimator=est,score=name,old=a[i],new=b[i],delta=delta[i]))
    pd.DataFrame(rows).to_csv(out/'feature_summary.csv',index=False)
    pd.DataFrame(detail,columns=e.KEY+['estimator','score','old','new','delta']).to_csv(out/'feature_mismatches.csv',index=False)
    return len(detail)


def r1_analysis(d,out):
    """R1 added baseline protocol, same five species splits and same L2 fit as E08B."""
    f=e.features(d,'crofton');err=e.labels(d,'crofton');y=err>10
    signed=100*(d.raw_pred_p_crofton.to_numpy()/d.ref_p_crofton.to_numpy()-1)
    main=(d.dataset=='SALMA')&(d.group==e.MAIN);other=(d.dataset=='SALMA')&~main;efd=d.dataset=='EFD'
    species=sorted(d.loc[main,'species'].unique());fixed=set(d.loc[d.split=='development','species'])
    rows=[];orientations=[]
    for repeat in range(5):
        dev=fixed if repeat==0 else set(np.random.default_rng(e.SEED+repeat).choice(species,44,replace=False))
        tr=main&d.species.isin(dev);te=main&~tr
        scores={k:f[k].to_numpy() for k in ['MMQA-S','MMQA-TS','MMQA-F','compactness']}
        for name,x in [('Area-dev',f.small_area.to_numpy()),('Perimeter-dev',np.log(d.raw_pred_p_crofton.to_numpy()))]:
            orient=1 if e.ranking(y[tr],x[tr])[0]>=.5 else -1;scores[name]=orient*x
            orientations.append(dict(repeat=repeat,score=name,direction=orient,dev_auc=e.ranking(y[tr],orient*x[tr])[0]))
        for name,cols in [('LR-Basic',e.BASIC),('LR-Multi',e.MULTI),('LR-Basic+S',e.BASIC+['MMQA-S']),('LR-Multi+S',e.MULTI+['MMQA-S'])]:scores[name]=e.fit_lr(f.loc[tr,cols],y[tr])(f[cols])
        for cohort,q in [('Main',te),('Additional',other),('EFD',efd),('Low-contrast',other&d.group.str.contains('low-contrast',case=False,na=False)),('Diverse morphology',other&d.group.str.contains('diverse morphology',case=False,na=False))]:
            for name,s in scores.items():
                auc,ap=e.ranking(y[q],s[q]);rows.append(dict(repeat=repeat,cohort=cohort,score=name,n=int(q.sum()),positives=int(y[q].sum()),auc=auc,ap=ap))
    pd.DataFrame(rows).to_csv(out/'r1_ranking.csv',index=False)
    pd.DataFrame(orientations).to_csv(out/'r1_orientation.csv',index=False)


# Comparison is row/column exact for identifiers and counts; tolerance only for floating statistics.
# CSV round-trip and different numeric-library versions may cause tiny floating differences.
def compare_csv(a,b,name):
    x=pd.read_csv(a);y=pd.read_csv(b)
    if list(x.columns)!=list(y.columns) or len(x)!=len(y):raise ValueError(f'{name}: schema/row count mismatch')
    rows=[]
    for c in x.columns:
        u=x[c];v=y[c]
        if pd.api.types.is_numeric_dtype(u) and pd.api.types.is_numeric_dtype(v) and not pd.api.types.is_bool_dtype(u):
            aa=u.to_numpy(float);bb=v.to_numpy(float)
            integer=pd.api.types.is_integer_dtype(u) and pd.api.types.is_integer_dtype(v)
            good=np.isclose(aa,bb,rtol=0 if integer else 1e-9,atol=0 if integer else 1e-10,equal_nan=True)
            exact=(aa==bb)|(np.isnan(aa)&np.isnan(bb));finite=np.isfinite(aa)&np.isfinite(bb)
            mx=float(np.max(np.abs(aa[finite]-bb[finite]))) if finite.any() else 0.
        else:
            exact=((u==v)|(u.isna()&v.isna())).to_numpy();good=exact;mx=np.nan
        rows.append(dict(file=name,column=c,n=len(x),exact=int(exact.sum()),within_tolerance=int(good.sum()),mismatch=int((~good).sum()),max_abs_delta=mx))
    return rows


def r1_frozen_compare(folder,out):
    rows=[]
    for name in ['r1_ranking.csv','r1_orientation.csv']:
        rows.extend(compare_csv(Path(__file__).resolve().parent/'frozen_r1'/name,folder/name,name))
    pd.DataFrame(rows).to_csv(out/'r1_frozen_comparison.csv',index=False)
    return sum(r['mismatch'] for r in rows)


def downstream(old,new,extra,out):
    dirs=[out/'frozen_table_reanalysis',out/'prediction_only_reanalysis']
    for d,p in zip([old,new],dirs):
        p.mkdir();e.analyze(d,p);r1_analysis(d,p)
    frozen=[];changes=[]
    for k,p in extra.items():
        if k=='pure':continue
        name=k+'.csv';frozen.extend(compare_csv(p,dirs[0]/name,name));changes.extend(compare_csv(dirs[0]/name,dirs[1]/name,name))
    for name in ['r1_ranking.csv','r1_orientation.csv']:changes.extend(compare_csv(dirs[0]/name,dirs[1]/name,name))
    pd.DataFrame(frozen).to_csv(out/'frozen_reanalysis_comparison.csv',index=False)
    pd.DataFrame(changes).to_csv(out/'downstream_comparison.csv',index=False)
    return sum(x['mismatch'] for x in frozen),sum(x['mismatch'] for x in changes),r1_frozen_compare(dirs[0],out)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',type=Path,default=Path('.'));ap.add_argument('--out',type=Path,default=Path('results/MQ_E09C_R2_Audit'));ap.add_argument('--limit',type=int,default=0,help='Smoke: selected leaf keys per dataset');ap.add_argument('--table-check',action='store_true',help='Verify/reanalyse frozen tables only; never a pixel audit');a=ap.parse_args()
    if a.limit<0 or (a.limit and a.table_check):ap.error('invalid limit/table-check combination')
    a.out.mkdir(parents=True,exist_ok=False)
    summary=dict(status='FAILED',pad=PAD,scales=SCALES,stage_rtol=RTOL,stage_atol=ATOL,warning='Prediction-only fixed-scale replay; raw and pure anchors retained after raw check. No new independent data, no physical truth, no relative scale replay.',versions=dict(python=sys.version,numpy=np.__version__,pandas=pd.__version__,opencv=cv2.__version__,scipy=scipy.__version__,skimage=skimage.__version__,pillow=PIL.__version__,platform=platform.platform()))
    try:
        print('Verifying frozen tables...',flush=True);d,paths,extra=load_frozen(a.root);summary['frozen_pairs']=len(d);summary['input_sha256']={k:v[1] for k,v in {**e.FILES,**EXTRA}.items()}
        if a.table_check:
            p=a.out/'frozen_table_reanalysis';p.mkdir();e.analyze(d,p);r1_analysis(d,p)
            rows=[]
            for k,v in extra.items():
                if k!='pure':rows.extend(compare_csv(v,p/(k+'.csv'),k+'.csv'))
            pd.DataFrame(rows).to_csv(a.out/'frozen_reanalysis_comparison.csv',index=False)
            summary.update(status='TABLE_CHECK_ONLY',replayed_pairs=0,frozen_reanalysis_mismatch_cells=sum(r['mismatch'] for r in rows),r1_frozen_reanalysis_mismatch_cells=r1_frozen_compare(p,a.out));return
        print('Verifying original ZIP hashes...',flush=True);archives=e.verified(a.root,e.ARCHIVES);summary['archive_sha256']={k:v[1] for k,v in e.ARCHIVES.items()}
        old=selected_cohort(d,a.limit).reset_index(drop=True);new,stage=replay(old,paths,archives,a.out)
        summary.update(replayed_pairs=len(old),pairs_by_dataset={k:int(v) for k,v in old.dataset.value_counts().items()},stage_rows=len(stage),stage_exact=int(stage.exact.sum()),stage_within_tolerance=int(stage.within_tolerance.sum()),stage_mismatches=int((~stage.within_tolerance).sum()),feature_mismatches=feature_compare(old,new,a.out))
        if a.limit:summary['status']='SMOKE_ONLY';return
        print('Replaying E08B and R1 table-level evaluation on both stage versions...',flush=True)
        b,c,r1=downstream(old,new,extra,a.out);summary.update(frozen_reanalysis_mismatch_cells=b,downstream_mismatch_cells=c,r1_frozen_reanalysis_mismatch_cells=r1)
        summary['status']='INVARIANCE_WITHIN_TOLERANCE' if not any([summary['stage_mismatches'],summary['feature_mismatches'],b,c]) else 'DIFFERENCES_REVIEW_REQUIRED'
        summary['r1_baseline_review_required']=bool(r1)
    except Exception as exc:summary['error']=str(exc);raise
    finally:
        (a.out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8');print(json.dumps(summary,indent=2),flush=True)
if __name__=='__main__':main()
