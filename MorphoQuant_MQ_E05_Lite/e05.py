"""MQ-E05: topology-safe equal-IoU controls, scale sensitivity and conditional label-level uncertainty."""
import argparse, hashlib, heapq, itertools, json, math, re, sys, zipfile
from pathlib import Path, PurePosixPath
from collections import defaultdict
import numpy as np
import pandas as pd
import cv2
from scipy.ndimage import label
from e02_compat import read_mask, auxiliary, MD5, NAME, digest
from e03 import (sha, cohort, read_checked, crop_all, iou, stats, perims, largest, fill, smooth, edge, distance, save, MAIN, EST, SEED, AUTO)
EXPECTED_BASE='111f18f59578e03db3e266cb59d9dfd26421f47c29ae46e0d5fabeecba27b938'
EXPECTED_SALMA='10f989b0813f67f67ab231966b42c9054242899859b46818824d76888ab21598'
OFF=[(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]

def topology(a):
    return cv2.connectedComponents(a.astype('uint8'),connectivity=8)[0]-1, int((fill(a)&~a).sum())

def simple_table():
    # Digital simple-point test: foreground 8-neighbour component count=1;
    # background 4-components adjacent to center=1. Border contact must exist.
    lut=np.zeros(256,bool)
    for code in range(256):
        m=np.zeros((3,3),bool)
        for j,(dy,dx) in enumerate(OFF):m[1+dy,1+dx]=bool(code&(1<<j))
        _,fg=label(m,structure=np.ones((3,3),int)); b=~m;b[1,1]=False
        labs,_=label(b,structure=np.array([[0,1,0],[1,1,1],[0,1,0]]));touch={labs[0,1],labs[1,0],labs[1,2],labs[2,1]}-{0}
        lut[code]=fg==1 and len(touch)==1
    return lut
LUT=simple_table()

def delete_simple(g,priority,k):
    # Each removed point preserves 8-FG/4-BG topology. Heap adds new boundary
    # candidates and revisits blocked points when their neighbourhood changes.
    p=np.pad(g,1);score=np.pad(priority,1,constant_values=np.inf);h,w=p.shape;queued=np.zeros(p.shape,bool);heap=[]
    def push(y,x):
        if p[y,x] and not queued[y,x] and (not p[y-1,x] or not p[y+1,x] or not p[y,x-1] or not p[y,x+1]):
            heapq.heappush(heap,(float(score[y,x]),y,x));queued[y,x]=True
    for y,x in zip(*np.nonzero(edge(p))):push(int(y),int(x))
    n=0
    while heap and n<k:
        _,y,x=heapq.heappop(heap);queued[y,x]=False
        if not p[y,x]:continue
        code=sum((1<<j) for j,(dy,dx) in enumerate(OFF) if p[y+dy,x+dx])
        if not LUT[code]:continue
        p[y,x]=False;n+=1
        for dy,dx in OFF:push(y+dy,x+dx)
    return p[1:-1,1:-1],n

def down(a,f):
    # Integer grid reduction; zero-pad right/bottom to whole blocks. No stretch.
    if f==1:return a.copy()
    h,w=a.shape;a=np.pad(a,((0,(-h)%f),(0,(-w)%f))); return a.reshape(a.shape[0]//f,f,a.shape[1]//f,f).mean(axis=(1,3))>=.5

def control(g,key,max_area=60000):
    f=1
    while g.sum()/f**2>max_area:f*=2
    g=down(g,f); g=np.pad(g,3); ar=int(g.sum()); n,h=topology(g)
    if n!=1 or h or ar<500:return [],dict(key=key,status='ineligible_reduced_geometry',grid_factor=f,area=ar,components=n,hole_area=h)
    ys,xs=np.indices(g.shape);rng=np.random.default_rng(int(hashlib.sha256((key+str(SEED)).encode()).hexdigest()[:16],16));theta=rng.uniform(0,2*np.pi);proj=xs*np.cos(theta)+ys*np.sin(theta)
    dep=cv2.distanceTransform(g.astype('uint8'),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
    # spatially periodic priority creates boundary-connected notches; not interior random holes
    transverse=-xs*np.sin(theta)+ys*np.cos(theta); wavelength=max(5.,math.sqrt(ar)/18); wave=(1+np.cos(2*np.pi*transverse/wavelength))/2
    priorities={'erosion':dep,'directional_cut':proj,'boundary_notches':dep/(.15+wave)**2}; raw=stats(g); rows=[]; fail=[]
    for target in (.95,.98):
        k=round(ar*(1-target)); local=[]
        for name,score in priorities.items():
            p,removed=delete_simple(g,score,k);n,h=topology(p)
            if removed!=k or int(p.sum())!=ar-k or n!=1 or h!=0 or np.any(p&~g):fail.append(f'{target}:{name}:{removed}/{k}:{n}:{h}');continue
            v=stats(p);r=dict(key=key,grid_factor=f,area=ar,target_iou=target,construction=name,deleted=k,actual_iou=iou(g,p),components=n,hole_area=h)
            for e in EST:r['rel_p_'+e]=v['p_'+e]/raw['p_'+e]-1;r['rel_c_'+e]=v['c_'+e]/raw['c_'+e]-1
            local.append(r)
        if len(local)==3 and max(r['actual_iou'] for r in local)-min(r['actual_iou'] for r in local)==0:rows.extend(local)
    return rows,dict(key=key,status='ok' if len(rows)==6 else 'partial_or_failed',grid_factor=f,area=ar,reason=';'.join(fail),valid_rows=len(rows))

def apply_order(a,order,sigma):
    d=a.copy()
    for op in order:
        if not d.any():return d
        if op=='L':d=largest(d)[0]
        elif op=='H':d=fill(d)
        else:d=smooth(d,sigma)
    return d

def order_rows(g,p,key,method):
    rawg,rawp=stats(g),stats(p); rows=[]
    for order in ('LHS','HLS','SLH','LSH'):
        # sequential differences explicitly order dependent; report raw -> each step -> final
        a,b=g,p; prev={e:(rawp['p_'+e]-rawg['p_'+e])/rawg['p_'+e] for e in EST}; parts={e:[] for e in EST}
        for op in order:
            a=apply_order(a,op,3.);b=apply_order(b,op,3.);sa,sb=stats(a),stats(b)
            for e in EST:
                gap=(sb['p_'+e]-sa['p_'+e])/rawg['p_'+e] if a.any() and b.any() else np.nan;parts[e].append(prev[e]-gap);prev[e]=gap
        for e in EST:rows.append(dict(key=key,method=method,order=order,estimator=e,original_iou=iou(g,p),raw_gap=(rawp['p_'+e]-rawg['p_'+e])/rawg['p_'+e],step1=parts[e][0],step2=parts[e][1],step3=parts[e][2],residual=prev[e],ref_self_iou=iou(g,a),pred_self_iou=iou(p,b),ref_empty=not a.any(),pred_empty=not b.any()))
    return rows

def resolution_rows(g,p,key,method):
    rawg,rawp=stats(g),stats(p);rows=[]
    for f in (1,2,4):
        a,b=down(g,f),down(p,f)
        for mode,s in [('raw',0.),('fixed_grid_px3',3.),('matched_native_px3',3./f)]:
            u,v=(a,b) if s==0 else (apply_order(a,'LHS',s),apply_order(b,'LHS',s)); su,sv=stats(u),stats(v)
            for e in EST:
                rows.append(dict(key=key,method=method,grid_factor=f,mode=mode,sigma_grid=s,estimator=e,ref_empty=not u.any(),pred_empty=not v.any(),pair_iou=iou(u,v),ref_p_native_equivalent=su['p_'+e]*f,pred_p_native_equivalent=sv['p_'+e]*f,reference_drift_native=su['p_'+e]*f/rawg['p_'+e]-1,relative_gap=(sv['p_'+e]-su['p_'+e])/su['p_'+e] if u.any() and v.any() and su['p_'+e]>0 else np.nan,ref_c=su['c_'+e],pred_c=sv['c_'+e]))
    return rows

def curvature_proxy(g,key):
    # High-turn points of the native reference exterior, sampled at 12 contour indices.
    # This is a geometric feature retention proxy, not an annotation of botanical serrations.
    a=largest(g)[0];cs,_=cv2.findContours(a.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE);c=max(cs,key=len)[:,0,:].astype(float)
    if len(c)<50:return []
    pre=c-np.roll(c,12,axis=0);post=np.roll(c,-12,axis=0)-c;den=np.linalg.norm(pre,axis=1)*np.linalg.norm(post,axis=1);ok=den>0;ang=np.zeros(len(c));ang[ok]=np.arccos(np.clip((pre[ok]*post[ok]).sum(1)/den[ok],-1,1)); high=ok&(ang>=np.quantile(ang[ok],.9));xy=c.astype(int);out=[]
    for s in (.75,1.5,3.):
        b=smooth(fill(a),s);d=distance(edge(b))[xy[:,1],xy[:,0]] if b.any() else np.full(len(c),np.nan)
        out.append(dict(key=key,sigma=s,n_contour=len(c),n_high_turn=int(high.sum()),median_high_turn_displacement_px=np.median(d[high]),p95_high_turn_displacement_px=np.quantile(d[high],.95),median_other_displacement_px=np.median(d[ok&~high]) if (ok&~high).any() else np.nan,ref_self_iou=iou(a,b)))
    return out

def synthetic_teeth():
    # Known periodic serrations, independent of dataset; compare perimeter excess and mask drift.
    y,x=np.indices((640,640));x=x-320;y=y-320;th=np.arctan2(y,x);rad=np.hypot(x,y);ellipse=1/np.sqrt((np.cos(th)/230)**2+(np.sin(th)/150)**2);base=rad<=ellipse;out=[]
    for amp in (1.,2.,4.,8.):
        for freq in (12,24,48):
            g=rad<=ellipse+amp*np.cos(freq*th)
            for s in (0.,.75,1.5,3.):
                b=smooth(g,s) if s else g;c=smooth(base,s) if s else base
                for e in EST:
                    excess=perims(g)[e]-perims(base)[e];remaining=perims(b)[e]-perims(c)[e]
                    out.append(dict(amplitude_px=amp,frequency=freq,sigma=s,estimator=e,raw_excess_perimeter=excess,remaining_excess=remaining,excess_retention=remaining/excess if excess>0 else np.nan,mask_self_iou=iou(g,b)))
    return out

def rank_analysis(stage,out,reps=2000):
    """Conditional label-level resampling: keep full observed leaves within each label.
    Species bootstrap weights unordered distinct-label pairs by multiplicities.
    This is not a biological population CI or independent pair bootstrap."""
    d=stage[stage.group==MAIN].copy(); nstage=7; rows=[];loo=[]; rawpairs=[]; rng=np.random.default_rng(SEED)
    for trait in ('c_crofton','c_cv'):
        valid=(d.ref_empty==0)&(d.pred_empty==0)&np.isfinite(d['ref_'+trait])&np.isfinite(d['pred_'+trait]);counts=d[valid].groupby('key').size();x=d[d.key.isin(counts[counts==3*nstage].index)]
        for method,m in x.groupby('method'):
            raw=m[m.stage=='raw'].groupby('species').agg(n=('key','nunique'),r=('ref_'+trait,'median'),p=('pred_'+trait,'median'));raw=raw[raw.n>=10].sort_index();names=raw.index.to_numpy();n=len(names)
            if n<2:continue
            ii,jj=np.triu_indices(n,1);dr=raw.r.to_numpy()[ii]-raw.r.to_numpy()[jj];dp=raw.p.to_numpy()[ii]-raw.p.to_numpy()[jj];rawrev=dr*dp<0
            draws=rng.multinomial(n,[1/n]*n,size=reps);weights=draws[:,ii]*draws[:,jj]
            for stage_name in ('filled','px075','px15','px3','relative005'):
                a=m[m.stage==stage_name].groupby('species').agg(r=('ref_'+trait,'median'),p=('pred_'+trait,'median')).reindex(names); rr=a.r.to_numpy();pp=a.p.to_numpy();dsr=rr[ii]-rr[jj];dsp=pp[ii]-pp[jj];rev=dr*dsp<0;refrev=dr*dsr<0
                for tol in (.02,.05,.10):
                    ok=(np.abs(dr)>tol)&np.isfinite(dsr)&np.isfinite(dsp);n_pair=int(ok.sum())
                    if not n_pair:continue
                    den=weights[:,ok].sum(1); w=weights[:,ok]; keep=den>0
                    vals={'raw_reversal':rawrev,'processed_reversal':rev,'reference_reversal':refrev,'reversal_reduction':rawrev.astype(int)-rev.astype(int)}
                    for metric,values in vals.items():
                        v=values[ok].astype(float); draws_v=(w[keep]@v)/den[keep];rows.append(dict(method=method,trait=trait,stage=stage_name,reference_gap=tol,metric=metric,n_species=n,n_pairs=n_pair,estimate=v.mean(),conditional_label_bootstrap_p025=np.quantile(draws_v,.025) if len(draws_v) else np.nan,conditional_label_bootstrap_p975=np.quantile(draws_v,.975) if len(draws_v) else np.nan,reps_valid=len(draws_v)))
                    for j,name in enumerate(names):
                        mask=ok&(ii!=j)&(jj!=j)
                        if mask.any():loo.append(dict(method=method,trait=trait,stage=stage_name,reference_gap=tol,excluded_species=name,n_pairs=int(mask.sum()),raw_reversal=rawrev[mask].mean(),processed_reversal=rev[mask].mean(),reference_reversal=refrev[mask].mean()))
                    if stage_name=='px3' and tol==.05:
                        for j in np.flatnonzero(ok):rawpairs.append(dict(method=method,trait=trait,species_a=names[ii[j]],species_b=names[jj[j]],raw_reference_difference=dr[j],raw_pred_difference=dp[j],processed_pred_difference=dsp[j],processed_reference_difference=dsr[j],raw_reversal=rawrev[j],processed_reversal=rev[j],reference_reversal=refrev[j]))
    for name,r in [('rank_label_bootstrap',rows),('rank_leave_one_species_out',loo),('rank_fixed_pairs_px3',rawpairs)]:save(out,name,r)
    return len(rows)

def fingerprint(a):
    x,y,w,h=cv2.boundingRect(a.astype('uint8'));b=a[y:y+h,x:x+w];return f'{h}x{w}:'+hashlib.sha256(np.packbits(b,axis=None).tobytes()).hexdigest()

def sheet_audit(z,base,out,max_pixels=50000000):
    # Exact component-shape match is a candidate scan link only, not plant provenance.
    sheets=defaultdict(list);refrows=base[(base.group==MAIN)&(base.method==AUTO[0])]
    for name in z.namelist():
        if auxiliary(name):continue
        p=PurePosixPath(name);q=[x.casefold() for x in p.parts]
        if 'leaf sheets' in q and 'main dataset' in q and p.suffix.lower()=='.png':
            i=q.index('leaf sheets');
            if len(q)>i+2:sheets[q[i+1]].append(name)
    candidates=[];audit=[]
    from PIL import Image
    import io
    for sp,g in refrows.groupby('species'):
        pool=defaultdict(list)
        for name in sheets.get(sp,[]):
            try:
                with Image.open(io.BytesIO(z.read(name))) as im:
                    if im.width*im.height>max_pixels:raise ValueError('sheet_pixel_cap')
                a,_=read_mask(z,name);n,l,st,_=cv2.connectedComponentsWithStats(a.astype('uint8'),connectivity=8)
                for j,(x,y,w,h,area) in enumerate(st[1:],1):
                    if area>=500:pool[fingerprint(l[y:y+h,x:x+w]==j)].append((name,j))
                audit.append(dict(species=sp,sheet=name,status='component_indexed',components=n-1))
            except Exception as e:audit.append(dict(species=sp,sheet=name,status='excluded',reason=str(e)))
        for r in g.to_dict('records'):
            try:
                a=read_checked(z,r,'ref');n,h=topology(a);matches=pool.get(fingerprint(a),[]) if n==1 else []
                candidates.append(dict(key=r['key'],species=sp,n_candidate_sheets=len(sheets.get(sp,[])),n_exact_component_matches=len(matches),candidate_scan=matches[0][0] if len(matches)==1 else '',component_id=matches[0][1] if len(matches)==1 else '',status='unique_exact_shape_candidate' if len(matches)==1 else 'unresolved_or_ambiguous'))
            except Exception as e:candidates.append(dict(key=r['key'],species=sp,status='error',reason=str(e)))
        print('sheet audit:',sp,flush=True)
    # Ensure a single sheet component is not claimed by multiple leaf keys.
    df=pd.DataFrame(candidates)
    if len(df) and 'candidate_scan' in df:
        ok=df.status=='unique_exact_shape_candidate';dup=df[ok].duplicated(['candidate_scan','component_id'],keep=False);df.loc[dup.index[dup],'status']='ambiguous_multiple_leaf_claims'
    df.to_csv(out/'scan_candidate_links.csv',index=False);save(out,'sheet_audit',audit)
    return int((df.status=='unique_exact_shape_candidate').sum()) if len(df) else 0

def run(a):
    a.out.mkdir(parents=True,exist_ok=False);print('Checking frozen inputs...',flush=True);sh=sha(a.salma);bh=sha(a.baseline)
    if not a.synthetic and (sh!=EXPECTED_SALMA or digest(a.salma)!=MD5 or bh!=EXPECTED_BASE):raise ValueError('frozen SALMA or E02 baseline hash mismatch')
    base=cohort(a.baseline,None if a.synthetic else 3365); summary=json.loads((a.e03/'summary.json').read_text());st=pd.read_csv(a.e03/'stage_metrics.csv');ca=pd.read_csv(a.e03/'controlled_audit.csv');
    if not a.synthetic:
        if summary.get('baseline_sha256')!=bh or summary.get('salma_sha256')!=sh or summary.get('accepted_leaves')!=3365:raise ValueError('E03 provenance mismatch')
        if sha(a.e03/'stage_metrics.csv')!='5a440a389e41270411207f4476adfd3244bf90938053305d2ac8e94a16c19dcf' or sha(a.e03/'controlled_audit.csv')!='56c81a5be890cb698735a9a0c6be32588eda8c6c46e2d40840d5e48a83251751':raise ValueError('E03 result file hashes differ from uploaded frozen result')
        if len(st)!=70665 or st.duplicated(['key','method','stage']).any() or set(st.key)!=set(base.key):raise ValueError('E03 stage coverage mismatch')
        if len(ca)!=64 or ca.key.nunique()!=64 or not set(ca.key)<=set(base.key):raise ValueError('E03 controlled cohort mismatch')
    keys=sorted(ca.key.unique());keys=keys[:a.limit] if a.limit else keys
    rank_n=rank_analysis(st,a.out,a.reps);save(a.out,'synthetic_serration',synthetic_teeth());print('Rank/serration summaries complete; selected masks:',len(keys),flush=True)
    ctrl=[];ctrl_audit=[];orders=[];res=[];curv=[];issues=[]; scan_n=0
    with zipfile.ZipFile(a.salma) as z:
        if len(z.namelist())!=len(set(z.namelist())):raise ValueError('duplicate ZIP member')
        selected=base[base.key.isin(keys)]
        for i,(key,g) in enumerate(selected.groupby('key',sort=True)):
            try:
                rr=g.to_dict('records');ref=read_checked(z,rr[0],'ref');pred=[read_checked(z,r,'pred') for r in rr];ref,*pred=crop_all([ref,*pred],16)
                # All three methods must replay area, overlap, and perimeters on this subset.
                for r,p in zip(rr,pred):
                    v=stats(ref);w=stats(p)
                    checks={'iou':iou(ref,p),'ref_area':v['area'],'pred_area':w['area']}
                    for e in EST:checks['ref_perim_'+e]=v['p_'+e];checks['pred_perim_'+e]=w['p_'+e]
                    if any(not np.isclose(float(r[k]),q,rtol=1e-7,atol=1e-8) for k,q in checks.items()):raise ValueError('baseline replay mismatch')
                c,ca1=control(ref,key);ctrl.extend(c);ctrl_audit.append(ca1);curv.extend(curvature_proxy(ref,key))
                for r,p in zip(rr,pred):orders.extend(order_rows(ref,p,key,r['method']));res.extend(resolution_rows(ref,p,key,r['method']))
            except Exception as e:issues.append(dict(key=key,reason=str(e)))
            print(f'leaf {i+1}/{len(keys)}; control rows {len(ctrl)}; issues {len(issues)}',flush=True)
        if a.scan_audit and not a.limit:scan_n=sheet_audit(z,base,a.out)
    for n,r in [('controlled_topology',ctrl),('controlled_audit',ctrl_audit),('order_sensitivity',orders),('resolution_sensitivity',res),('reference_turn_proxy',curv),('issues',issues)]:save(a.out,n,r)
    for name,rows,group,col in [('controlled_summary',ctrl,['construction','target_iou'],'rel_p_crofton'),('order_summary',orders,['method','order','estimator'],'residual'),('resolution_summary',res,['method','grid_factor','mode','estimator'],'relative_gap')]:
        if rows:
            df=pd.DataFrame(rows);df['abs_value']=df[col].abs();df.groupby(group).agg(n=(col,'count'),median_signed=(col,'median'),median_abs=('abs_value','median')).reset_index().to_csv(a.out/(name+'.csv'),index=False)
        else:save(a.out,name,[])
    status='SYNTHETIC_ONLY' if a.synthetic else ('SMOKE_ONLY' if not issues and len(ctrl)>0 else 'SMOKE_REVIEW') if a.limit else 'REVIEW_REQUIRED' if not issues and len(ctrl)>=30*6 else 'REVIEW_COVERAGE'
    result=dict(status=status,baseline_sha256=bh,salma_sha256=sh,e03_stage_sha256=sha(a.e03/'stage_metrics.csv'),e03_leaves=int(st.key.nunique()),selected_leaves=len(keys),control_complete_leaves=sum(x.get('valid_rows')==6 for x in ctrl_audit),control_rows=len(ctrl),rank_bootstrap_rows=rank_n,order_rows=len(orders),resolution_rows=len(res),issues=len(issues),scan_audit_requested=a.scan_audit,unique_scan_candidates=scan_n,seed=SEED,bootstrap_reps=a.reps,warning='Equal-IoU controls use reduced grids when needed; synthetic serrations and geometric turn proxies are not botanical truth. Species-label bootstrap conditional on observed leaves; scan candidates not validated plant IDs. No automatic novelty or population inference.')
    (a.out/'summary.json').write_text(json.dumps(result,indent=2));print(status,flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--salma',type=Path,default=Path('data/raw/salma')/NAME);p.add_argument('--baseline',type=Path,default=Path('results/CS_V2_E02A_R_Lite/metrics.csv'));p.add_argument('--e03',type=Path,default=Path('results/MQ_E03_R_Lite'));p.add_argument('--out',type=Path,required=True);p.add_argument('--limit',type=int,default=0);p.add_argument('--reps',type=int,default=2000);p.add_argument('--scan-audit',action='store_true');p.add_argument('--synthetic',action='store_true');a=p.parse_args();run(a)
if __name__=='__main__':main()
