"""MQ-E03: paired, reference-relative mask mechanism diagnostics. CPU only."""
import argparse, hashlib, itertools, json, math, sys, zipfile, traceback
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
import cv2
from PIL import Image, ImageDraw
from scipy.ndimage import binary_fill_holes
from scipy.stats import spearmanr, rankdata
from skimage.measure import perimeter_crofton
from e02_compat import read_mask, classify, AUTO, MD5, NAME, digest
cv2.setNumThreads(1)
SCALES=('px075','px15','px3','relative005')
EST=('crofton','cv')
SEED=20261213
EXPECTED=3365
MAIN='salma benchmark dataset / main dataset'

def save(out,name,rows,columns=None):
    pd.DataFrame(rows,columns=columns).to_csv(out/(name+'.csv'),index=False)

def sha(p):return digest(p,'sha256')

def cohort(path,expected=EXPECTED):
    df=pd.read_csv(path,dtype={'key':str,'reference_foreground':str,'pred_foreground':str})
    d=df[(df.dataset=='salma') & df.method.isin(AUTO)].copy()
    if d.duplicated(['key','method']).any():raise ValueError('duplicate baseline key/method')
    sizes=d.groupby('key').method.nunique();d=d[d.key.isin(sizes[sizes==3].index)].copy()
    if expected is not None and d.key.nunique()!=expected:raise ValueError(f'cohort {d.key.nunique()} != frozen {expected}')
    for col in ['group','species','reference','reference_foreground','height','width']:
        if (d.groupby('key')[col].nunique(dropna=False)!=1).any():raise ValueError('inconsistent baseline '+col)
    return d.sort_values(['key','method'])

def iou(g,p):
    u=np.count_nonzero(g|p);return np.count_nonzero(g&p)/u if u else np.nan

def crop_all(masks,pad):
    # union bounding box, no resampling. Pad with background including at original edges.
    boxes=[cv2.boundingRect(a.astype('uint8')) for a in masks]
    if any(w==0 or h==0 for x,y,w,h in boxes):raise ValueError('empty mask')
    x0=min(x for x,y,w,h in boxes);y0=min(y for x,y,w,h in boxes)
    x1=max(x+w for x,y,w,h in boxes);y1=max(y+h for x,y,w,h in boxes)
    return [np.pad(a[y0:y1,x0:x1],pad) for a in masks]

def perims(a):
    c,_=cv2.findContours(a.astype('uint8'),cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE)
    return {'cv':float(sum(cv2.arcLength(x,True) for x in c)), 'crofton':float(perimeter_crofton(a,directions=4))}

def largest(a):
    n,lab,stats,_=cv2.connectedComponentsWithStats(a.astype('uint8'),connectivity=8)
    if n<=1:raise ValueError('empty foreground')
    return lab==1+int(np.argmax(stats[1:,cv2.CC_STAT_AREA])),n-1

def fill(a):return binary_fill_holes(a) # 4-connected background, 8-connected foreground

def smooth(a,sigma):
    return cv2.GaussianBlur(a.astype('float32'),(0,0),sigmaX=sigma,sigmaY=sigma,borderType=cv2.BORDER_CONSTANT)>=.5

def stats(a):
    ar=int(a.sum());p=perims(a)
    return dict(area=ar,**{'p_'+e:p[e] for e in EST},**{'c_'+e:4*math.pi*ar/p[e]**2 if p[e]>0 else np.nan for e in EST})

def stages(a,sigmas):
    lcc,n=largest(a);f=fill(lcc);holes=f&~lcc
    nh=cv2.connectedComponents(holes.astype('uint8'),connectivity=4)[0]-1
    maps={'raw':a,'lcc':lcc,'filled':f}
    maps.update({s:smooth(f,v) for s,v in sigmas.items()})
    vals={s:stats(v) for s,v in maps.items()}
    for s,v in maps.items():
        vals[s]['self_iou']=iou(a,v);vals[s]['empty']=int(not v.any())
    return maps,vals,n,nh

def edge(a):return a & ~cv2.erode(a.astype('uint8'),cv2.getStructuringElement(cv2.MORPH_CROSS,(3,3)),borderType=cv2.BORDER_CONSTANT,borderValue=0).astype(bool)

def band(a,n):return a & ~cv2.erode(a.astype('uint8'),cv2.getStructuringElement(cv2.MORPH_CROSS,(3,3)),iterations=n,borderType=cv2.BORDER_CONSTANT,borderValue=0).astype(bool)

def distance(e):return cv2.distanceTransform((~e).astype('uint8'),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)

def boundary(g,p,diag):
    ge,pe=edge(g),edge(p)
    if not ge.any() or not pe.any():raise ValueError('empty boundary')
    d1=distance(ge)[pe];d2=distance(pe)[ge];d={}
    # L1 distance to background equals repeated cross erosion depth.
    gd=cv2.distanceTransform(g.astype('uint8'),cv2.DIST_L1,3);pdst=cv2.distanceTransform(p.astype('uint8'),cv2.DIST_L1,3)
    for n in (1,2,4):
        d[f'biou_{n}px']=iou(g & (gd<=n),p & (pdst<=n))
        d[f'nsd_{n}px']=(np.count_nonzero(d1<=n)+np.count_nonzero(d2<=n))/(len(d1)+len(d2))
    n=max(1,int(round(.02*diag)));d['biou_2pct_diag']=iou(g & (gd<=n),p & (pdst<=n));d['biou_2pct_width_px']=n
    d['assd_px']=float((d1.sum(dtype=float)+d2.sum(dtype=float))/(len(d1)+len(d2)))
    d['hd95_px']=float(max(np.quantile(d1,.95),np.quantile(d2,.95)))
    return d

def decomp(gv,pv,s):
    d={}
    for e in EST:
        k='p_'+e;r=gv['raw'][k]
        if r<=0:raise ValueError('zero reference perimeter')
        gap=lambda st: (pv[st][k]-gv[st][k])/r
        vals=[gap('raw'),gap('lcc'),gap('filled'),gap(s)]
        terms=[vals[0]-vals[1],vals[1]-vals[2],vals[2]-vals[3],vals[3]]
        for k1,v in zip(('component','hole','scale','residual'),terms):d[e+'_'+k1]=v
        d[e+'_raw_gap']=vals[0];d[e+'_closure']=vals[0]-sum(terms)
        d[e+'_abs_gap_reduction']=abs(vals[0])-abs(vals[3])
    return d

def parse_foreground(value):
    """Decode legacy E02 polarity tokens, preserving actual foreground level."""
    token=str(value).strip().casefold()
    if token=='true':return 1
    if token=='false':return 0
    try:
        n=float(token)
    except (ValueError,TypeError):
        raise ValueError(f'invalid foreground token: {value!r}') from None
    if not math.isfinite(n) or not n.is_integer():
        raise ValueError(f'invalid foreground token: {value!r}')
    return int(n)

def read_checked(z,r,role):
    n=r['reference'] if role=='ref' else r['prediction'];a,pol=read_mask(z,n)
    # check frozen polarity, dimensions, key and role (paths must be exact published names)
    if parse_foreground(pol)!=parse_foreground(r['reference_foreground' if role=='ref' else 'pred_foreground']):raise ValueError('foreground changed')
    if a.shape!=(int(r['height']),int(r['width'])):raise ValueError('dimensions changed')
    c=classify(n,'salma')
    if c is None or c[0]!=role or ' / '.join(c[1])!=r['key'] or (role=='pred' and c[2]!=r['method']):raise ValueError('path classification mismatch')
    return a

def baseline_check(r,gv,pv,b,ov,gn,pn):
    checks={'iou':ov,'boundary_iou_2px':b['biou_2px'],'ref_components':gn,'pred_components':pn}
    for side,v in [('ref',gv),('pred',pv)]:
        checks[side+'_area']=v['raw']['area']
        for e in EST:
            checks[side+'_perim_'+e]=v['raw']['p_'+e];checks[side+'_circ_'+e]=v['raw']['c_'+e]
    for k,v in checks.items():
        if not np.isclose(float(r[k]),v,rtol=1e-7,atol=1e-8,equal_nan=True):raise ValueError(f'baseline replay mismatch {k}: {r[k]} vs {v}')

def choose_examples(d):
    # fixed error strata using E02 values only: low/median/high error among IoU>=.95, two each
    keys=set()
    for m in AUTO:
        a=d[(d.method==m)&(d.group==MAIN)&(d.iou>=.95)].assign(err=lambda x:x.rel_perim_crofton.abs()).sort_values(['err','key'])
        if len(a):
            for idx in [0,min(1,len(a)-1),len(a)//2,min(len(a)//2+1,len(a)-1),max(0,len(a)-2),len(a)-1]:keys.add(a.iloc[idx].key)
    return keys

def overlay(g,p):
    arr=np.full((*g.shape,3),245,dtype=np.uint8);arr[g&p]=(105,105,105);arr[g&~p]=(35,108,180);arr[p&~g]=(208,82,51)
    return Image.fromarray(arr)

def panel(out,key,gm,pm,meta):
    im=Image.new('RGB',(900,500),'white');draw=ImageDraw.Draw(im)
    draw.text((10,5),meta['method']+'  IoU='+format(meta['iou'],'.4f')+'  perimeter gap='+format(meta['raw_gap'],'.1%'),fill='black')
    for i,s in enumerate(('raw','lcc','filled','px15','px3','relative005')):
        x=(i%3)*300;y=30+(i//3)*230
        v=overlay(gm[s],pm[s]);v.thumbnail((290,195),Image.Resampling.NEAREST);im.paste(v,(x+(300-v.width)//2,y+20));draw.text((x+8,y+3),s,fill='black')
    draw.text((10,485),'Gray: overlap  Blue: reference only  Red: prediction only; resized for display only',fill='black')
    name=hashlib.sha256((key+'|'+meta['method']).encode()).hexdigest()[:16]+'.png';(out/'panels').mkdir(exist_ok=True);im.save(out/'panels'/name);return name

def controlled(g,key):
    """Same exact deletion count; mechanisms are constructions, not real errors."""
    ar=int(g.sum()); ncomp=cv2.connectedComponents(g.astype('uint8'))[0]-1
    if ncomp!=1 or np.any(fill(g)!=g) or ar<500:return [],'ineligible_geometry'
    ys,xs=np.nonzero(g);dep=cv2.distanceTransform(g.astype('uint8'),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)[ys,xs]
    # deterministic sample-specific RNG, fixed angle cut, ties for erosion random but seeded
    rng=np.random.default_rng(int(hashlib.sha256((key+str(SEED)).encode()).hexdigest()[:16],16));tie=rng.random(ar)
    theta=rng.uniform(0,2*math.pi);proj=xs*np.cos(theta)+ys*np.sin(theta)
    erosion=np.lexsort((tie,dep));cut=np.argsort(proj,kind='stable')
    results=[]
    for target in (.95,.98):
        k=int(round(ar*(1-target)))
        # scatter removals in a near-boundary band, wider than minimum erosion depth
        depth=dep[erosion[min(k-1,ar-1)]];pool=np.flatnonzero(dep<=max(2,2*depth))
        if k<1 or len(pool)<k:continue
        scattered=rng.choice(pool,k,replace=False)
        for tag,ids in [('distance_ordered_erosion',erosion[:k]),('local_directional_cut',cut[:k]),('scattered_near_boundary_removal',scattered)]:
            p=g.copy();p[ys[ids],xs[ids]]=False
            if int(p.sum())!=ar-k:raise AssertionError('wrong deletion count')
            gv,pv=stats(g),stats(p);row=dict(key=key,construction=tag,target_iou=target,actual_iou=iou(g,p),deleted=k,area=ar,components=cv2.connectedComponents(p.astype('uint8'))[0]-1,holes=int((fill(p)&~p).sum()))
            for e in EST:row['rel_p_'+e]=pv['p_'+e]/gv['p_'+e]-1;row['rel_c_'+e]=pv['c_'+e]/gv['c_'+e]-1
            results.append(row)
    return results,'ok' if results else 'no_valid_target'

def auc(y,score):
    y=np.asarray(y,bool);n=y.sum();m=len(y)-n
    return float((rankdata(score)[y].sum()-n*(n+1)/2)/(n*m)) if n and m else np.nan

def summarize(out,df,stage):
    dec=[];corr=[];ranks=[];pairs=[];meds=[]
    for (group,method),x in df.groupby(['group','method']):
        for threshold in (0,.95,.98):
            g=x[x.iou>=threshold]
            if not len(g):continue
            for s in SCALES:
                for e in EST:
                    cols=[f'{s}_{e}_{c}' for c in ('raw_gap','component','hole','scale','residual','abs_gap_reduction','closure')]
                    d=dict(group=group,method=method,min_iou=threshold,scale=s,estimator=e,n=len(g),overestimate_fraction=(g[cols[0]]>0).mean(),median_abs_raw=g[cols[0]].abs().median(),median_abs_residual=g[cols[4]].abs().median(),fraction_abs_gap_reduced=(g[cols[5]]>0).mean())
                    d.update({c.split(e+'_',1)[1]+'_median':g[c].median() for c in cols});dec.append(d)
            # reference-required descriptive score comparisons; no fit or data-driven threshold
            for metric in ('iou','biou_1px','biou_2px','biou_4px','biou_2pct_diag','nsd_1px','nsd_2px','nsd_4px','assd_px','hd95_px','assd_rel_radius','hd95_rel_radius'):
                for e in EST:
                    y=g['px15_'+e+'_raw_gap'].abs();v=g[metric];ok=np.isfinite(y)&np.isfinite(v);a=y[ok];b=v[ok];score=b if metric.startswith(('assd','hd95')) else -b
                    rho=spearmanr(b,a).statistic if len(a)>2 and a.nunique()>1 and b.nunique()>1 else np.nan
                    corr.append(dict(group=group,method=method,min_iou=threshold,metric=metric,estimator=e,n=len(a),spearman=rho,risk_auc_10pct=auc(a>.1,score),n_risk=int((a>.1).sum())))
    # Size stratification, fixed quantile boundaries from the common reference cohort, not prediction performance.
    size=[]
    for (group,method),g in df.groupby(['group','method']):
        bins=pd.qcut(g.ref_area,4,duplicates='drop') if g.ref_area.nunique()>1 else pd.Series(['all']*len(g),index=g.index)
        for label,x in g.groupby(bins,observed=True):
            size.append(dict(group=group,method=method,area_bin=str(label),n=len(x),median_area=x.ref_area.median(),median_iou=x.iou.median(),median_raw_gap=x.px15_crofton_raw_gap.median(),median_component=x.px15_crofton_component.median(),median_hole=x.px15_crofton_hole.median(),median_scale=x.px15_crofton_scale.median(),median_residual=x.px15_crofton_residual.median()))
    # For each trait, require finite values for all stages and methods on the same leaf.
    valid_keys={}
    rank_audit=[]
    for trait in ('area','p_crofton','p_cv','c_crofton','c_cv'):
        good=np.isfinite(stage['ref_'+trait])&np.isfinite(stage['pred_'+trait])&(stage.ref_area>0)&(stage.pred_area>0)
        counts=stage[good].groupby('key').size(); valid_keys[trait]=set(counts[counts==len(AUTO)*7].index)
        rank_audit.append(dict(trait=trait,n_available=stage.key.nunique(),n_valid_all_stages_methods=len(valid_keys[trait])))
    save(out,'rank_cohort_audit',rank_audit)
    # Identical leaves, reference definition matched separately for every stage.
    for (group,method,st),g in stage.groupby(['group','method','stage']):
        if group!=MAIN:continue
        for trait in ('area','p_crofton','p_cv','c_crofton','c_cv'):
            a=g[g.key.isin(valid_keys[trait])].groupby('species').agg(n=('key','nunique'),r=('ref_'+trait,'median'),p=('pred_'+trait,'median'));a=a[(a.n>=10)&np.isfinite(a.r)&np.isfinite(a.p)]
            for sp,r in a.iterrows():meds.append(dict(group=group,method=method,stage=st,trait=trait,species=sp,n=r.n,ref_median=r.r,pred_median=r.p))
            for tol in ((0,.02,.05,.10) if trait.startswith('c_') else (0,.05,.10,.20)):
                ii,jj=np.triu_indices(len(a),1);rr=a.r.to_numpy();pp=a.p.to_numpy();dr=rr[ii]-rr[jj];dp=pp[ii]-pp[jj]
                gap=np.abs(dr) if trait.startswith('c_') else np.abs(dr)/np.maximum((np.abs(rr[ii])+np.abs(rr[jj]))/2,1e-15)
                eligible=gap>tol;reverse=dr*dp<0;tie=dp==0;total=int(eligible.sum());rev=int((eligible&reverse).sum());ties=int((eligible&tie).sum())
                if tol==(.05 if trait.startswith('c_') else .10):
                    names=a.index.to_numpy()
                    for i in np.flatnonzero(eligible):pairs.append(dict(method=method,stage=st,trait=trait,species_a=names[ii[i]],species_b=names[jj[i]],ref_gap=gap[i],ref_diff=dr[i],pred_diff=dp[i],reversal=reverse[i],pred_tie=tie[i]))
                ranks.append(dict(group=group,method=method,stage=st,trait=trait,min_reference_gap=tol,n_species=len(a),eligible_pairs=total,reversals=rev,pred_ties=ties,fraction=rev/total if total else np.nan,spearman=spearmanr(a.r,a.p).statistic if len(a)>2 and a.r.nunique()>1 and a.p.nunique()>1 else np.nan))
    # On the fixed raw-eligible species pairs, report changes in reference ordering too.
    stability=[]
    if meds:
        for (m,t),x in pd.DataFrame(meds).groupby(['method','trait']):
            raw=x[x.stage=='raw'].set_index('species');tol=.05 if t.startswith('c_') else .10
            for st,y in x.groupby('stage'):
                y=y.set_index('species').reindex(raw.index);ii,jj=np.triu_indices(len(raw),1)
                r=raw.ref_median.to_numpy();p=raw.pred_median.to_numpy();dr=r[ii]-r[jj];dp=p[ii]-p[jj]
                gap=np.abs(dr) if t.startswith('c_') else np.abs(dr)/np.maximum((np.abs(r[ii])+np.abs(r[jj]))/2,1e-15)
                sr=y.ref_median.to_numpy();sp=y.pred_median.to_numpy();dsr=sr[ii]-sr[jj];dsp=sp[ii]-sp[jj]
                ok=(gap>tol)&np.isfinite(dsr)&np.isfinite(dsp);n=int(ok.sum())
                stability.append(dict(method=m,trait=t,stage=st,raw_reference_gap=tol,raw_eligible=int((gap>tol).sum()),evaluated=n,raw_prediction_reversals=int((ok&(dr*dp<0)).sum()),stage_reference_reversals_vs_raw=int((ok&(dr*dsr<0)).sum()),stage_prediction_reversals_vs_raw=int((ok&(dr*dsp<0)).sum()),stage_prediction_reversals_vs_stage_reference=int((ok&(dsr*dsp<0)).sum()),stage_reference_ties=int((ok&(dsr==0)).sum()),stage_prediction_ties=int((ok&(dsp==0)).sum())))
    save(out,'rank_stability',stability)
    for name,rows in [('decomposition_summary',dec),('boundary_metrics_summary',corr),('size_strata',size),('rank_summary',ranks),('rank_pairs_material',pairs),('species_medians',meds)]:save(out,name,rows)

def efd_audit(path,out):
    if not path.exists():return {'status':'missing'}
    inventory=[];refs=defaultdict(list);pred=defaultdict(list);pairs=[]
    with zipfile.ZipFile(path) as z:
        for n in z.namelist():
            if n.endswith('/'):continue
            c=classify(n,'efd');inventory.append(dict(path=n,size=z.getinfo(n).file_size,role=c[0] if c else 'other',key=' / '.join(c[1]) if c else ''))
            if c and c[0] in ('ref','pred'):(refs if c[0]=='ref' else pred)[c[1]].append(n)
        for k in sorted(set(refs)|set(pred)):
            r=refs[k];p=pred[k];row=dict(key=' / '.join(k),n_ref=len(r),n_pred=len(p),reference='|'.join(r),prediction='|'.join(p),status='missing_or_duplicate')
            if len(r)==len(p)==1:
                try:
                    a,_=read_mask(z,r[0]);b,_=read_mask(z,p[0]);row.update(ref_shape=str(a.shape),pred_shape=str(b.shape),status='candidate_same_shape_roi_unverified' if a.shape==b.shape else 'shape_mismatch')
                except Exception as e:row['status']='invalid_mask:'+str(e)
            pairs.append(row)
    save(out,'efd_inventory',inventory);save(out,'efd_pairs',pairs)
    return dict(status='AUDIT_ONLY_ROI_UNVERIFIED',sha256=sha(path),n_ref_keys=len(refs),n_pred_keys=len(pred),same_shape_candidates=sum(r['status']=='candidate_same_shape_roi_unverified' for r in pairs))

def run(a):
    a.out.mkdir(parents=True,exist_ok=False)
    print('Verifying SALMA archive and frozen baseline...',flush=True)
    checksum=digest(a.salma);sh=sha(a.salma)
    if not a.synthetic and checksum!=MD5:raise ValueError('SALMA official MD5 mismatch')
    base=cohort(a.baseline,None if a.synthetic else EXPECTED)
    src=a.baseline.parent/'sources.csv'
    if not a.synthetic:
        ss=pd.read_csv(src);ss=ss[ss.dataset=='salma'];
        if len(ss)!=1 or ss.iloc[0].sha256!=sh:raise ValueError('SALMA SHA256 differs from E02A-R')
    allbase=pd.read_csv(a.baseline);allbase=allbase[(allbase.dataset=='salma')&allbase.method.isin(AUTO)].copy();allbase['in_common']=allbase.key.isin(base.key); audit=allbase.groupby(['group','method','in_common']).agg(n=('key','size'),median_iou=('iou','median'),median_ref_area=('ref_area','median'),median_signed_perimeter=('rel_perim_crofton','median')).reset_index();audit.to_csv(a.out/'baseline_selection_audit.csv',index=False)
    examples=choose_examples(base)
    keys=list(base.key.unique());rng=np.random.default_rng(SEED)
    main=base[(base.group==MAIN)&(base.method==AUTO[0])]
    # one leaf per species label, fixed seed, independent of errors; no replacement after failure
    ctrlkeys={rng.choice(np.array(sorted(g.key))) for _,g in main.groupby('species')}
    if a.synthetic:ctrlkeys=set(keys)
    if a.limit:keys=keys[:a.limit]
    selected=base[base.key.isin(keys)];save(a.out,'frozen_cohort',selected[['key','group','species','method','reference','prediction']])
    rows=[];stage=[];issues=[];control=[];ctrl_audit=[];visual=[]
    with zipfile.ZipFile(a.salma) as z:
        if len(z.namelist())!=len(set(z.namelist())):raise ValueError('duplicate ZIP members')
        for idx,(key,g) in enumerate(selected.groupby('key',sort=True)):
            try:
                rr=g.to_dict('records');ref=read_checked(z,rr[0],'ref');preds=[read_checked(z,r,'pred') for r in rr];diag=math.hypot(*ref.shape)
                radius=math.sqrt(ref.sum()/math.pi);sigmas={'px075':.75,'px15':1.5,'px3':3.,'relative005':max(.25,.005*radius)}
                pad=max(12,math.ceil(4*max(sigmas.values()))+2)
                ref,*preds=crop_all([ref,*preds],pad);gm,gv,gn,gh=stages(ref,sigmas)
                local=[];localstage=[];localvisual=[]
                for r,p in zip(rr,preds):
                    pm,pv,pn,ph=stages(p,sigmas);b=boundary(ref,p,diag);ov=iou(ref,p);baseline_check(r,gv,pv,b,ov,gn,pn)
                    d=dict(key=key,group=r['group'],species=r['species'],method=r['method'],iou=ov,ref_area=gv['raw']['area'],ref_components=gn,pred_components=pn,ref_holes=gh,pred_holes=ph,ref_hole_area=gv['filled']['area']-gv['lcc']['area'],pred_hole_area=pv['filled']['area']-pv['lcc']['area'],sigma_relative=sigmas['relative005'],**b)
                    d['assd_rel_radius']=b['assd_px']/radius;d['hd95_rel_radius']=b['hd95_px']/radius
                    for s in SCALES:d.update({s+'_'+k:v for k,v in decomp(gv,pv,s).items()})
                    for s in gm:
                        localstage.append(dict(key=key,group=r['group'],species=r['species'],method=r['method'],stage=s,original_iou=ov,modified_pair_iou=iou(gm[s],pm[s]),**{'ref_'+k:v for k,v in gv[s].items()},**{'pred_'+k:v for k,v in pv[s].items()}))
                    if key in examples or (a.synthetic and idx==0):
                        name=panel(a.out,key,gm,pm,dict(method=r['method'],iou=ov,raw_gap=d['px15_crofton_raw_gap']));localvisual.append(dict(key=key,method=r['method'],panel=name))
                    local.append(d)
                rows.extend(local);stage.extend(localstage);visual.extend(localvisual)
                if key in ctrlkeys:
                    try:
                        cr,st=controlled(ref,key);control.extend(cr);ctrl_audit.append(dict(key=key,status=st))
                    except Exception as e:ctrl_audit.append(dict(key=key,status='error:'+str(e)))
            except Exception as e:issues.append(dict(key=key,reason=str(e)))
            if idx%25==0 or idx+1==len(keys):print(f'leaf {idx+1}/{len(keys)}; accepted {len(rows)//3}; excluded {len(issues)}',flush=True)
    for name,data in [('mechanism_pairs',rows),('stage_metrics',stage),('issues',issues),('controlled',control),('controlled_audit',ctrl_audit),('visual_manifest',visual)]:save(a.out,name,data)
    if rows:summarize(a.out,pd.DataFrame(rows),pd.DataFrame(stage))
    ext={'status':'not_requested'}
    if a.efd_audit:
        try:ext=efd_audit(a.efd,a.out)
        except Exception as e:ext={'status':'audit_error','reason':str(e)}
    status='SYNTHETIC_ONLY' if a.synthetic else ('SMOKE_ONLY' if len(rows)==3*len(keys) and len(keys)>0 and not issues else 'SMOKE_FAILED') if a.limit else 'REVIEW_REQUIRED' if len(rows)==EXPECTED*3 else 'REVIEW_COHORT_MISMATCH'
    summary=dict(status=status,baseline_sha256=sha(a.baseline),salma_md5=checksum,salma_sha256=sh,frozen_leaves=int(base.key.nunique()),selected_leaves=len(keys),accepted_leaves=len(rows)//3,accepted_pairs=len(rows),excluded_leaves=len(issues),controlled_selected=len(ctrlkeys & set(keys)),controlled_rows=len(control),external=ext,seed=SEED,scales=list(SCALES),versions=dict(python=sys.version,numpy=np.__version__,pandas=pd.__version__,opencv=cv2.__version__),warning='Descriptive reference-relative diagnostics; not causal attribution, physical truth, population inference or model validation. No automatic novelty decision.')
    (a.out/'summary.json').write_text(json.dumps(summary,indent=2));print(status,flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--baseline',type=Path,default=Path('results/CS_V2_E02A_R_Lite/metrics.csv'));p.add_argument('--salma',type=Path,default=Path('data/raw/salma')/NAME);p.add_argument('--efd',type=Path,default=Path('data/raw/efd/data.zip'));p.add_argument('--efd-audit',action='store_true');p.add_argument('--out',type=Path,required=True);p.add_argument('--limit',type=int,default=0);p.add_argument('--synthetic',action='store_true');a=p.parse_args();run(a)
if __name__=='__main__':main()
