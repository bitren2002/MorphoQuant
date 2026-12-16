"""CPU-only published-mask audit; no inference or model execution."""
import argparse, io, json, zipfile, re, sys, platform
from pathlib import Path,PurePosixPath
from collections import defaultdict,Counter
import numpy as np
import pandas as pd
import cv2
from PIL import Image
from skimage.measure import perimeter_crofton
from scipy.ndimage import binary_erosion,binary_dilation
from download import digest,MD5,NAME
cv2.setNumThreads(1)
METHODS={'otsu':'Otsu','fameles':'FAMeLeS','optimal':'Optimal','salma':'SALMA',**{f'salma_{i}':f'SALMA_{i}' for i in range(1,5)}}
METHOD_ALIASES={**METHODS,'fameeles':'FAMeLeS'}
AUTO=['Otsu','FAMeLeS','SALMA']
TRAITS=['area','perim_crofton','perim_cv','circ_crofton','circ_cv','solidity']
TOLS=[.01,.05,.10]
def norm(s):return re.sub(r'[^a-z0-9]+','',s.casefold())
def parts(s):return list(PurePosixPath(s).parts)
def stemparts(p):return tuple(x.casefold() for x in p[:-1])+ (PurePosixPath(p[-1]).stem.casefold(),)
def auxiliary(name):
 return any(x.casefold()=='__macosx' or x.startswith('._') or x.casefold()=='.ds_store' for x in parts(name))
def classify(name,ds):
 if auxiliary(name):return None
 p=parts(name); q=[norm(x) for x in p]; ext=PurePosixPath(name).suffix.lower()
 if ext not in ('.png','.jpg','.jpeg','.tif','.tiff','.bmp'):return None
 if ds=='salma':
  for folder,role in [('leafimages','ref'),('leafsegmentationsbymethod','pred')]:
   if folder in q:
    i=q.index(folder); tail=p[i+1:]; prefix=tuple(x.casefold() for x in p[:i]);
    if len(tail)<2:return None
    if role=='ref':return ('ref' if ext=='.png' else 'image',prefix+stemparts(tail),None)
    if ext!='.png':return None
    indices=[j for j,x in enumerate(tail[:-1]) if x.casefold() in METHOD_ALIASES]
    if len(indices)!=1:return None
    j=indices[0]; method=METHOD_ALIASES[tail[j].casefold()]; tail=[x for k,x in enumerate(tail) if k!=j and x.casefold()!='colsgrad'];return ('pred',prefix+stemparts(tail),method)
 else:
  for i,x in enumerate(p[:-1]):
   m=re.fullmatch(r'(binarized_image_final|binarized_images|rotated_images|cropped_images)_(.+)',x,re.I)
   if m:
    tag,group=m.groups(); role={'binarized_image_final':'ref','binarized_images':'pred','rotated_images':'rotated','cropped_images':'crop'}[tag.lower()];return (role,tuple(y.casefold() for y in p[:i])+(group.casefold(),)+stemparts(p[i+1:]),'EFD_auto' if role=='pred' else None)
 return None
def read_mask(z,n):
 with Image.open(io.BytesIO(z.read(n))) as im:
  if im.mode=='P':im=im.convert('RGB')
  a=np.asarray(im)
 if a.ndim==3:
  if a.shape[2] not in (3,4) or not np.all(a[:,:,:3]==a[:,:,0,None]) or (a.shape[2]==4 and not np.all(a[:,:,3]==255)):raise ValueError('non_grayscale_or_transparent')
  a=a[:,:,0]
 if a.ndim!=2:raise ValueError('not_2d')
 u=np.unique(a)
 if len(u)!=2:
  if len(u)==1:raise ValueError('constant_mask')
  raise ValueError('nonbinary_mask')
 border=np.concatenate([a[0],a[-1],a[:,0],a[:,-1]])
 frac=np.mean(border==u[0]);
 if .1<frac<.9:raise ValueError('ambiguous_border_polarity')
 return a==(u[1] if frac>=.9 else u[0]),str(u[1] if frac>=.9 else u[0])
def traits(a):
 ar=float(a.sum()); contours,_=cv2.findContours(a.astype('uint8'),cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE)
 pc=float(sum(cv2.arcLength(c,True) for c in contours)); pr=float(perimeter_crofton(np.pad(a,1),directions=4)); pts=np.concatenate(contours,axis=0); hull=cv2.convexHull(pts); h=np.zeros(a.shape,'uint8');cv2.fillConvexPoly(h,hull,1)
 return dict(area=ar,perim_cv=pc,perim_crofton=pr,circ_cv=4*np.pi*ar/pc**2 if pc else np.nan,circ_crofton=4*np.pi*ar/pr**2 if pr else np.nan,solidity=ar/h.sum() if h.sum() else np.nan)
def metrics(g,s):
 if g.shape!=s.shape:raise ValueError('shape_mismatch_no_resize')
 if not g.any() or not s.any():raise ValueError('empty_mask')
 inter=(g&s).sum();union=(g|s).sum(); gi=g&~binary_erosion(g,iterations=2);si=s&~binary_erosion(s,iterations=2)
 a=traits(g); b=traits(s);d={'iou':inter/union,'dice':2*inter/(g.sum()+s.sum()),'boundary_iou_2px':(gi&si).sum()/(gi|si).sum(),'ref_components':cv2.connectedComponents(g.astype('uint8'))[0]-1,'pred_components':cv2.connectedComponents(s.astype('uint8'))[0]-1}
 for t in TRAITS:
  d['ref_'+t]=a[t]; d['pred_'+t]=b[t];d['rel_'+t]=(b[t]-a[t])/a[t] if a[t]>0 else np.nan
 return d
def run_archive(path,ds,rows,issues,inventory,limit=0):
 with zipfile.ZipFile(path) as z:
  ref=defaultdict(list);pred=defaultdict(list);images=defaultdict(list)
  for name in z.namelist():
   if auxiliary(name):continue
   c=classify(name,ds)
   if c:
    role,key,method=c;inventory.append(dict(dataset=ds,role=role,key=' / '.join(key),method=method,path=name))
    if role=='ref':ref[key].append(name)
    elif role=='pred':pred[(key,method)].append(name)
    else:images[key].append(name)
   elif PurePosixPath(name).suffix.lower() in ('.png','.jpg','.jpeg','.json','.csv'):inventory.append(dict(dataset=ds,role='unmapped',path=name))
  for key,method in sorted(pred):
   if key not in ref:issues.append(dict(dataset=ds,key=' / '.join(key),method=method,reason='prediction_without_exact_reference',path=pred[key,method][0]))
  keys=sorted(ref);keys=keys[:limit] if limit else keys
  for idx,key in enumerate(keys):
   label=' / '.join(key); species=key[-2] if ds=='salma' and len(key)>1 else 'unresolved';group=' / '.join(key[:-2]) if ds=='salma' else ' / '.join(key[:-1]);
   if len(ref[key])!=1:issues.append(dict(dataset=ds,key=label,reason='duplicate_reference'));continue
   try:g,gpol=read_mask(z,ref[key][0])
   except Exception as e:issues.append(dict(dataset=ds,key=label,reason=str(e),path=ref[key][0]));continue
   img_status='not_required_for_mask_metrics'
   if ds=='salma':
    if len(images[key])==1:
     try:
      with Image.open(io.BytesIO(z.read(images[key][0]))) as im:img_status='matched' if im.size==(g.shape[1],g.shape[0]) else 'shape_mismatch'
     except Exception:img_status='decode_error'
    else:img_status='missing_or_ambiguous'
    if img_status!='matched':issues.append(dict(dataset=ds,key=label,reason='image_'+img_status));continue
   for method in (list(METHODS.values()) if ds=='salma' else ['EFD_auto']):
    paths=pred.get((key,method),[])
    if len(paths)!=1:
     if method in AUTO or ds!='salma' or len(paths)>1:issues.append(dict(dataset=ds,key=label,method=method,reason='missing_or_duplicate_prediction'))
     continue
    try:
     s,spol=read_mask(z,paths[0]);d=metrics(g,s); rows.append(dict(dataset=ds,key=label,group=group,species=species,method=method,role='oracle' if method=='Optimal' else 'published_output',reference=ref[key][0],prediction=paths[0],image_status=img_status,reference_foreground=gpol,pred_foreground=spol,height=g.shape[0],width=g.shape[1],**d))
    except Exception as e:issues.append(dict(dataset=ds,key=label,method=method,reason=str(e),path=paths[0]))
   if idx%200==0:print(ds,idx+1,'/',len(keys),flush=True)
 return len(ref)
def summarize(df,out):
 summary=[]; risk=[]; pairs=[]; species=[]
 if df.empty:
  for name in ['method_summary','high_iou_risk','matched_iou_pairs','species_descriptive']:pd.DataFrame().to_csv(out/(name+'.csv'),index=False)
  return
 for (ds,group,m),g in df.groupby(['dataset','group','method']):
  for t in TRAITS:
   r=g['rel_'+t].dropna();summary.append(dict(dataset=ds,group=group,method=m,trait=t,n=len(r),median_iou=g.iou.median(),median_signed=r.median(),median_abs=r.abs().median(),p90_abs=r.abs().quantile(.9)))
   for iou in [.90,.95,.98]:
    a=g[g.iou>=iou]['rel_'+t].dropna()
    for tol in TOLS:risk.append(dict(dataset=ds,group=group,method=m,trait=t,min_iou=iou,tolerance=tol,n=len(a),exceed=int((a.abs()>tol).sum()),fraction=(a.abs()>tol).mean() if len(a) else np.nan))
 for (ds,group,k),g in df[(df.role!='oracle')&df.method.isin(AUTO)].groupby(['dataset','group','key']):
  a=g.to_dict('records')
  for i,x in enumerate(a):
   for y in a[i+1:]:
    if abs(x['iou']-y['iou'])<=.005 and min(x['iou'],y['iou'])>=.90:
     for t in TRAITS:pairs.append(dict(dataset=ds,group=group,key=k,species=x['species'],method_a=x['method'],method_b=y['method'],iou_a=x['iou'],iou_b=y['iou'],trait=t,abs_error_a=abs(x['rel_'+t]),abs_error_b=abs(y['rel_'+t]),abs_error_gap=abs(x['rel_'+t])-abs(y['rel_'+t])))
 # species descriptive medians only; same complete sample set per group for primary methods
 for group,g in df[(df.dataset=='salma')&df.method.isin(AUTO)].groupby('group'):
  counts=g.groupby('key').method.nunique();g=g[g.key.isin(counts[counts==len(AUTO)].index)]
  for (sp,m),s in g.groupby(['species','method']):
   for t in TRAITS:species.append(dict(group=group,species=sp,method=m,trait=t,n=s.key.nunique(),reference_median=s['ref_'+t].median(),prediction_median=s['pred_'+t].median()))
 for name,data in [('method_summary',summary),('high_iou_risk',risk),('matched_iou_pairs',pairs),('species_descriptive',species)]:pd.DataFrame(data).to_csv(out/(name+'.csv'),index=False)
def main():
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('data/raw'));p.add_argument('--out',type=Path,required=True);p.add_argument('--salma',type=Path);p.add_argument('--efd',type=Path);p.add_argument('--limit',type=int,default=0);p.add_argument('--synthetic',action='store_true');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
 rows=[];issues=[];inv=[];sources=[]; totals={}
 for ds,path in [('salma',a.salma or a.root/'salma'/NAME),('efd',a.efd or a.root/'efd'/'data.zip')]:
  if not path.exists():issues.append(dict(dataset=ds,reason='archive_missing'));continue
  md5=digest(path);sha=digest(path,'sha256');sources.append(dict(dataset=ds,path=str(path),md5=md5,sha256=sha,integrity='official_md5_verified' if ds=='salma' and md5==MD5 else 'local_hash_only'))
  if ds=='salma' and md5!=MD5 and not a.synthetic:issues.append(dict(dataset=ds,reason='official_md5_mismatch'));continue
  try:totals[ds]=run_archive(path,ds,rows,issues,inv,a.limit)
  except Exception as e:issues.append(dict(dataset=ds,reason='archive_failure:'+str(e)))
 df=pd.DataFrame(rows);df.to_csv(a.out/'metrics.csv',index=False);pd.DataFrame(issues).to_csv(a.out/'issues.csv',index=False);pd.DataFrame(inv).to_csv(a.out/'inventory.csv',index=False);pd.DataFrame(sources).to_csv(a.out/'sources.csv',index=False);summarize(df,a.out)
 cov={}; gates={}
 if not df.empty:
  for ds,g in df.groupby('dataset'):cov[ds]=dict(samples=int(g.key.nunique()),methods=g.method.value_counts().to_dict(),groups=int(g.group.nunique()))
  g=df[(df.dataset=='salma')&df.method.isin(AUTO)]; counts=g.groupby('key').method.nunique();complete=g[g.key.isin(counts[counts==3].index)];gates={'complete_3method_leaves':int(complete.key.nunique()),'candidate_species_labels':int(complete.species.nunique()),'efd_paired_masks':int(df[df.dataset=='efd'].key.nunique())}
 main_coverage_ok=bool(not a.limit and gates.get('complete_3method_leaves',0)>=1000 and gates.get('candidate_species_labels',0)>=30)
 external_coverage_ok=bool(gates.get('efd_paired_masks',0)>0)
 status='SYNTHETIC_ONLY' if a.synthetic else ('SMOKE_ONLY' if a.limit else ('STOP_OR_REVIEW_COVERAGE' if not main_coverage_ok else ('REVIEW_REQUIRED' if external_coverage_ok else 'MAIN_COVERAGE_MET_EXTERNAL_PENDING')))
 (a.out/'summary.json').write_text(json.dumps(dict(status=status,main_coverage_ok=main_coverage_ok,external_coverage_ok=external_coverage_ok,limit=a.limit,reference_counts=totals,coverage=cov,gates=gates,issues=len(issues),python=sys.version,versions={'numpy':np.__version__,'pandas':pd.__version__,'opencv':cv2.__version__},warnings=['Published outputs may include training leaves; not independent model validation.','Species path labels and scan/plant identity unverified; no population inference.','External mask pairs require semantic ROI verification.','Relative mask-derived traits are not physical truth.']),indent=2),encoding='utf8');print(status)
if __name__=='__main__':main()
