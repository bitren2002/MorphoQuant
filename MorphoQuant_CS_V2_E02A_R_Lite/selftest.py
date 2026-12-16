import tempfile,zipfile,io,subprocess,sys,json
from pathlib import Path
import numpy as np
from PIL import Image
import pandas as pd
from lite import metrics,read_mask,classify,auxiliary
HERE=Path(__file__).resolve().parent
def img(a,fmt='PNG'):
 b=io.BytesIO();Image.fromarray(a.astype('uint8')).save(b,format=fmt);return b.getvalue()
def main():
 g=np.zeros((80,80),bool);g[10:70,10:70]=True;s=g.copy();s[20:23,10:12]=False
 assert metrics(g,g)['iou']==1 and metrics(g,g)['rel_area']==0
 assert abs(metrics(g,s)['rel_area']+6/3600)<1e-10
 assert metrics(g,s)['iou']<1
 with tempfile.TemporaryDirectory() as td:
  p=Path(td);z=p/'salma.zip';e=p/'efd.zip'
  with zipfile.ZipFile(z,'w') as f:
   for leaf in ['001','002']:
    base='Main/Leaf Images/Species A/'+leaf;f.writestr(base+'.png',img(g*255));f.writestr(base+'.jpg',img(g*255,'JPEG'))
    for method in ['Otsu','FAMEeLeS','ColsGrad/SALMA','Optimal']:
     f.writestr('Main/Leaf Segmentations by Method/'+method+'/Species A/'+leaf+'.png',img((g if method=='Optimal' else s)*255))
   f.writestr('Main/Leaf Segmentations by Method/Otsu/Species B/001.png',img(s*255))
   f.writestr('Main/Leaf Images/Species A/003.png',img(g*255));f.writestr('Main/Leaf Images/Species A/003.jpg',img(g*255,'JPEG'));f.writestr('Main/Leaf Segmentations by Method/Otsu/Species A/003.png',img(np.pad(s,((0,5),(0,0)))*255))
   f.writestr('__MACOSX/Main/Leaf Images/Species A/._001.png',b'AppleDouble')
   f.writestr('Main/Leaf Segmentations by Method/FAMEeLeS/Species A/._001.png',b'AppleDouble')
  with zipfile.ZipFile(e,'w') as f:
   f.writestr('data/binarized_image_final_quercus/leaf_01.png',img((~g)*255));f.writestr('data/binarized_images_quercus/leaf_01.png',img(s*255))
  subprocess.run([sys.executable,str(HERE/'lite.py'),'--salma',str(z),'--efd',str(e),'--out',str(p/'out'),'--synthetic'],check=True)
  d=pd.read_csv(p/'out/metrics.csv');q=json.loads((p/'out/summary.json').read_text());assert len(d)==9 and q['status']=='SYNTHETIC_ONLY' and q['gates']['complete_3method_leaves']==2
  assert q['reference_counts']['salma']==3 and len(d[d.method=='FAMeLeS'])==2
  assert len(d[d.role=='oracle'])==2 and d[d.dataset=='efd'].iou.iloc[0]>.99
  issues=pd.read_csv(p/'out/issues.csv');assert 'shape_mismatch_no_resize' in set(issues.reason) and 'prediction_without_exact_reference' in set(issues.reason)
  pairs=pd.read_csv(p/'out/matched_iou_pairs.csv');assert not pairs.method_a.eq('Optimal').any() and not pairs.method_b.eq('Optimal').any()
 print('SYNTHETIC END-TO-END PASSED; real archive validation pending')
if __name__=='__main__':main()
