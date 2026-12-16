"""MQ-E04: published external mask pairs, documented frame audit, no registration."""
import argparse, hashlib, io, json, math, re, sys, zipfile
from pathlib import Path, PurePosixPath
from collections import defaultdict, Counter
import numpy as np
import pandas as pd
from PIL import Image
from e02_compat import auxiliary, read_mask
from e03 import (sha, crop_all, stages, decomp, boundary, iou, panel, SCALES, EST, save, auc, stats, edge, distance)
from scipy.stats import spearmanr
EXPECTED_SHA='09ee8857b22b711f2cde74dd716e48ec5370532eff4880118f31740f16e9450a'
DOC='https://maple60.github.io/leaf-contour-efd/usage.html'
DATA='https://doi.org/10.5061/dryad.6t1g1jxdh'

def identify(n):
    if auxiliary(n) or n.endswith('/'): return None
    p=PurePosixPath(n); parts=p.parts
    for i,part in enumerate(parts[:-1]):
        m=re.fullmatch(r'(binarized_image_final|binarized_images|rotated_images|cropped_images|metadata|contour)_(.+)',part,re.I)
        if not m: continue
        tag,group=m.groups(); tag=tag.lower(); ext=p.suffix.lower(); stem=p.stem.casefold()
        roles={'binarized_image_final':'ref','binarized_images':'pred','rotated_images':'rotated','cropped_images':'crop','metadata':'metadata','contour':'contour'}
        role=roles[tag]
        if ext not in ({'.json'} if role=='metadata' else {'.csv'} if role=='contour' else {'.png','.jpg','.jpeg','.tif','.tiff'}): return None
        if role=='pred':
            if not stem.endswith('_otsu'): return None
            stem=stem[:-5]
        if role=='crop': stem=re.sub(r'_roi_(\d+)$',r'_\1',stem)
        return ('/'.join(x.casefold() for x in parts[:i]),group.casefold(),'/'.join([*(x.casefold() for x in parts[i+1:-1]),stem])),role
    return None

def index(names):
    d=defaultdict(lambda:defaultdict(list)); inv=[]
    for n in names:
        if n.endswith('/') or auxiliary(n): continue
        hit=identify(n)
        if hit:
            k,r=hit; d[k][r].append(n); inv.append(dict(key=' / '.join(k),role=r,path=n))
    return d,inv

def image_size(z,n):
    with Image.open(io.BytesIO(z.read(n))) as im: return (im.height,im.width)

def parse_size(v):
    if isinstance(v,dict):
        if {'height','width'}<=set(v): return (int(v['height']),int(v['width']))
        if {'h','w'}<=set(v): return (int(v['h']),int(v['w']))
    if isinstance(v,(tuple,list)) and len(v)==2: return tuple(int(x) for x in v)
    return None

def frame_check(meta,key,shape,rotshape):
    """Documented post-rotation workflow + per-ROI metadata, not physical truth."""
    src=meta.get('source') or {}; rot=meta.get('rotation') or {}; bn=meta.get('binarization') or {}
    stem=key[2].rsplit('/',1)[-1]; m=re.fullmatch(r'(.+)_(\d+)',stem)
    image_id=PurePosixPath(str(src.get('image_id','')).replace('\\','/')).stem.casefold()
    # image_id may contain dots; direct basename first, then known extension removal
    rawid=PurePosixPath(str(src.get('image_id','')).replace('\\','/')).name.casefold()
    roi=src.get('roi_index'); dim=parse_size(rot.get('rotated_size'))
    angle=rot.get('angle_deg'); method=str(bn.get('method','')).strip().casefold()
    try: valid_id=bool(m and m.group(1) in (rawid,image_id) and int(roi)==int(m.group(2)))
    except (TypeError,ValueError): valid_id=False
    try: finite_angle=math.isfinite(float(angle))
    except (TypeError,ValueError): finite_angle=False
    flags=dict(source_id=rawid,roi_index=roi,rotation_deg=angle,rotated_size=json.dumps(rot.get('rotated_size')),rotated_image_shape=str(rotshape),mask_shape=str(shape),method_metadata=method,manually_edited=bn.get('manually_edited'),px_per_cm=(meta.get('scale') or {}).get('px_per_cm'),source_roi_match=valid_id,history_present=bool(meta.get('processing_history')),roi_metadata_present=bool(meta.get('roi')))
    # Docs do not specify dimension order; actual rotated image shape is the anchor.
    # Dict explicitly height/width is checked in that order; lists may be x,y or y,x.
    dims=rot.get('rotated_size'); dim_ok=dim is not None and (dim==shape or (isinstance(dims,(tuple,list)) and dim[::-1]==shape))
    flags['metadata_size_match']=dim_ok
    errors=[]
    if not valid_id: errors.append('source_or_roi_id_unverified')
    if method!='otsu': errors.append('metadata_method_not_otsu')
    if not finite_angle: errors.append('rotation_angle_unverified')
    if shape!=rotshape: errors.append('rotated_image_shape_mismatch')
    if not dim_ok: errors.append('rotation_metadata_shape_mismatch')
    if not flags['roi_metadata_present']: errors.append('roi_metadata_missing')
    return flags,errors

def summarize(out,rows,stage):
    df=pd.DataFrame(rows); st=pd.DataFrame(stage); summaries=[]; bounds=[]; drift=[]
    if not df.empty:
        # group and edit-status separately, plus pooled; no tuning on external results
        for label,block in [('all',df),*list(df.groupby('group')), *[(f'edited={x}',g) for x,g in df.groupby('edited_status')],*[(f'contour={x}',g) for x,g in df.groupby('contour_check')]]:
            for threshold in (0,.90,.95,.98):
                g=block[block.iou>=threshold]
                for s in SCALES:
                    for e in EST:
                        prefix=s+'_'+e+'_'; vals=g[prefix+'raw_gap']; v=g[prefix+'residual']; ok=np.isfinite(vals)&np.isfinite(v); h=g[ok]; vals=vals[ok];v=v[ok]
                        if not len(h): continue
                        summaries.append(dict(stratum=label,min_iou=threshold,scale=s,estimator=e,n=len(h),n_scan_labels=h.scan_label.nunique(),median_abs_raw=vals.abs().median(),median_abs_residual=v.abs().median(),median_signed_raw=vals.median(),median_signed_residual=v.median(),fraction_positive=(vals>0).mean(),fraction_reduced=(v.abs()<vals.abs()).mean(),**{k+'_median':h[prefix+k].median() for k in ('component','hole','scale','closure')}))
                for metric in ('iou','biou_1px','biou_2px','biou_4px','biou_2pct_diag','nsd_1px','nsd_2px','nsd_4px','assd_px','hd95_px','assd_rel_radius','hd95_rel_radius'):
                    for e in EST:
                        a=g['px3_'+e+'_raw_gap'].abs(); b=g[metric]; ok=np.isfinite(a)&np.isfinite(b); a=a[ok];b=b[ok]
                        if not len(a):continue
                        bounds.append(dict(stratum=label,min_iou=threshold,metric=metric,estimator=e,n=len(a),n_risk=int((a>.1).sum()),spearman=spearmanr(b,a).statistic if len(a)>2 and a.nunique()>1 and b.nunique()>1 else np.nan,risk_auc_10pct=auc(a>.1,b if metric.startswith(('assd','hd95')) else -b)))
        raw=st[st.stage=='raw'].set_index('key')
        for (group,s),g in st.groupby(['group','stage']):
            for e in EST:
                for threshold in (0,.95,.98):
                    g1=g[g.original_iou>=threshold].set_index('key'); r=raw.reindex(g1.index)
                    valid=(g1.ref_empty==0)&(g1.pred_empty==0)&(r['ref_p_'+e]>0)&(r['pred_p_'+e]>0); g1=g1[valid];r=r[valid]
                    if not len(g1):continue
                    drift.append(dict(group=group,stage=s,estimator=e,min_iou=threshold,n=len(g1),ref_abs_perimeter_drift_median=(g1['ref_p_'+e]/r['ref_p_'+e]-1).abs().median(),pred_signed_perimeter_drift_median=(g1['pred_p_'+e]/r['pred_p_'+e]-1).median(),ref_self_iou_median=g1.ref_self_iou.median(),ref_abs_circularity_drift_median=(g1['ref_c_'+e]/r['ref_c_'+e]-1).abs().median()))
    for n,r in [('decomposition_summary',summaries),('boundary_metrics_summary',bounds),('reference_drift',drift)]:save(out,n,r)

def run(a):
    a.out.mkdir(parents=True,exist_ok=False); print('Hashing external archive...',flush=True); sh=sha(a.efd)
    if not a.synthetic and sh!=EXPECTED_SHA:raise ValueError('External SHA256 differs from E03-R audit; verify archive before use')
    audit=[];rows=[];stage=[];diagnostic=[];visual=[];issues=[];native=[]
    with zipfile.ZipFile(a.efd) as z:
        names=z.namelist()
        if len(names)!=len(set(names)):raise ValueError('duplicate ZIP member')
        d,inv=index(names); save(a.out,'inventory',inv)
        species=[n for n in names if not auxiliary(n) and PurePosixPath(n).name.casefold()=='species_name.csv'];
        if len(species)==1:(a.out/'published_species_name.csv').write_bytes(z.read(species[0]))
        candidates=[k for k,v in sorted(d.items()) if v.get('ref') or v.get('pred')]; pairs=[k for k in candidates if len(d[k]['ref'])==len(d[k]['pred'])==1]
        print(f'Unique filename candidates: {len(pairs)} / {len(candidates)}',flush=True)
        selected=pairs[:a.limit] if a.limit else pairs
        if a.limit:
            # interleave groups so smoke does not test only Quercus
            buckets=defaultdict(list)
            for k in pairs:buckets[k[1]].append(k)
            selected=[]
            while len(selected)<min(a.limit,len(pairs)):
                for g in sorted(buckets):
                    if buckets[g] and len(selected)<a.limit:selected.append(buckets[g].pop(0))
        for k in candidates:
            if k not in pairs: audit.append(dict(key=' / '.join(k),group=k[1],status='missing_or_duplicate',n_ref=len(d[k]['ref']),n_pred=len(d[k]['pred'])))
        for i,k in enumerate(selected):
            if i%10==0:print(f'Checking pair {i+1}/{len(selected)}',flush=True)
            v=d[k]; key=' / '.join(k); g=p=None; rec=dict(key=key,group=k[1],reference=v['ref'][0],prediction=v['pred'][0],n_ref=1,n_pred=1,metadata_paths='|'.join(v['metadata']),rotated_paths='|'.join(v['rotated']))
            try:
                g,gpol=read_mask(z,v['ref'][0]);p,ppol=read_mask(z,v['pred'][0]);rec.update(ref_shape=str(g.shape),pred_shape=str(p.shape),ref_foreground=gpol,pred_foreground=ppol)
                # native individual mask descriptors only, no paired error for uncertain frames
                if len(v['metadata'])!=1 or len(v['rotated'])!=1:raise ValueError('missing_or_duplicate_metadata_or_rotated_image')
                meta=json.loads(z.read(v['metadata'][0]).decode('utf-8-sig'));rotshape=image_size(z,v['rotated'][0]); flags,errors=frame_check(meta,k,g.shape,rotshape);rec.update(flags)
                if g.shape!=p.shape:errors.append('mask_shape_mismatch')
                # Published final contour coordinates are an additional frame check, not an alignment search.
                if len(v['contour'])==1:
                    try:
                        c=pd.read_csv(io.BytesIO(z.read(v['contour'][0])));xy=c[['x','y']].apply(pd.to_numeric,errors='raise').to_numpy(float)
                        if len(xy)==0 or not np.isfinite(xy).all():raise ValueError('empty_or_invalid_contour')
                        xx,yy=np.rint(xy).astype(int).T;inside=(xx>=0)&(xx<g.shape[1])&(yy>=0)&(yy<g.shape[0]);rec['contour_in_bounds_fraction']=float(inside.mean())
                        dd=distance(edge(g))[yy[inside],xx[inside]] if inside.any() else np.array([]);rec['contour_near_final_edge_fraction']=float((dd<=2).sum()/len(xy));rec['contour_check']='consistent' if rec['contour_near_final_edge_fraction']>=.95 else 'coordinate_convention_needs_review'
                    except Exception as exc:rec['contour_check']='unparsed:'+str(exc)
                else:rec['contour_check']='missing_or_duplicate'
                # Contour export may use a different convention; explicitly report diagnostic rather than transform.
                if errors:raise ValueError(';'.join(errors))
                rec['status']='documented_frame_supported'; audit.append(rec)
            except Exception as e:
                rec.update(status='unverified',reason=str(e));audit.append(rec);issues.append(dict(key=key,reason=str(e))); 
                if len(diagnostic)<12:diagnostic.append({k1:rec[k1] for k1 in rec})
                for role,m in [('reference',g),('prediction',p)]:
                    if m is not None and m.any():native.append(dict(key=key,role=role,shape=str(m.shape),**stats(m)))
                continue
            try:
                radius=math.sqrt(g.sum()/math.pi); sig={'px075':.75,'px15':1.5,'px3':3.,'relative005':max(.25,.005*radius)}; diag=math.hypot(*g.shape);g,p=crop_all([g,p],max(12,math.ceil(4*max(sig.values()))+2));gm,gv,gn,gh=stages(g,sig);pm,pv,pn,ph=stages(p,sig);ov=iou(g,p);b=boundary(g,p,diag)
                row=dict(key=key,group=k[1],scan_label=f'{k[1]}/{rec["source_id"]}',edited_status=str(rec['manually_edited']),method='EFD_auto_Otsu',contour_check=rec.get('contour_check','unknown'),iou=ov,ref_area=gv['raw']['area'],ref_components=gn,pred_components=pn,ref_holes=gh,pred_holes=ph,sigma_relative=sig['relative005'],**b);row.update(assd_rel_radius=b['assd_px']/radius,hd95_rel_radius=b['hd95_px']/radius)
                for s in SCALES:
                    row.update({s+'_'+q:w for q,w in decomp(gv,pv,s).items()})
                    # empty processed mask invalid for paired perimeter/circularity interpretation
                    if gv[s]['empty'] or pv[s]['empty']:
                        for e in EST:
                            for q in ('component','hole','scale','residual','raw_gap','closure','abs_gap_reduction'):row[s+'_'+e+'_'+q]=np.nan
                if i<8 or (i%100==0):visual.append(dict(key=key,panel=panel(a.out,key,gm,pm,dict(method='EFD_auto_Otsu',contour_check=rec.get('contour_check','unknown'),iou=ov,raw_gap=row['px15_crofton_raw_gap']))))
                rows.append(row)
                for s in gm:stage.append(dict(key=key,group=k[1],stage=s,original_iou=ov,modified_pair_iou=iou(gm[s],pm[s]),**{'ref_'+q:w for q,w in gv[s].items()},**{'pred_'+q:w for q,w in pv[s].items()}))
            except Exception as e:issues.append(dict(key=key,reason='measurement:'+str(e)))
            if i%10==0 or i+1==len(selected):print(f'pair {i+1}/{len(selected)}; measured {len(rows)}; issues {len(issues)}',flush=True)
    for n,r in [('frame_audit',audit),('issues',issues),('mechanism_pairs',rows),('stage_metrics',stage),('visual_manifest',visual),('unverified_native_traits',native)]:save(a.out,n,r)
    (a.out/'metadata_diagnostic.json').write_text(json.dumps(diagnostic,ensure_ascii=False,indent=2,default=str))
    summarize(a.out,rows,stage)
    df=pd.DataFrame(rows); n98=int((df.iou>=.98).sum()) if len(df) else 0
    status='SYNTHETIC_ONLY' if a.synthetic else ('SMOKE_ONLY' if rows and not issues else 'SMOKE_REVIEW') if a.limit else 'REVIEW_REQUIRED' if len(rows)>=100 and n98>=30 else 'REVIEW_EXTERNAL_COVERAGE'
    summary=dict(status=status,sha256=sh,filename_candidates=len(pairs),selected=len(selected),frame_supported=sum(x['status']=='documented_frame_supported' for x in audit),measured=len(rows),issues=len(issues),high_iou_098=n98,groups=dict(Counter(r['group'] for r in rows)),scan_labels=len(set(r['scan_label'] for r in rows)),workflow_source=DOC,data_source=DATA,warning='Documented same rotated frame + per-ROI checks, not independent physical truth; final masks may reflect manual editing and petiole convention. No resizing, alignment search, parameter tuning or population inference. Coverage thresholds exploratory.')
    (a.out/'summary.json').write_text(json.dumps(summary,indent=2));print(status,flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--efd',type=Path,default=Path('data/raw/efd/data.zip'));p.add_argument('--out',type=Path,required=True);p.add_argument('--limit',type=int,default=0);p.add_argument('--synthetic',action='store_true');a=p.parse_args();run(a)
if __name__=='__main__':main()
