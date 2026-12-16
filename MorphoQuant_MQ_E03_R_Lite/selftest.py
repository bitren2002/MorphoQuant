import tempfile, zipfile, io, json, subprocess, sys
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from e02_compat import metrics, run_archive
from e03 import *
HERE=Path(__file__).resolve().parent

def png(a,fmt='PNG'):
    b=io.BytesIO();Image.fromarray(a.astype('uint8')*255).save(b,format=fmt);return b.getvalue()

def bool_png(a):
    b=io.BytesIO();Image.fromarray(a.astype(bool)).save(b,format='PNG');return b.getvalue()

def main():
    assert [parse_foreground(x) for x in ('True','False','255','0','1','255.0')]==[1,0,255,0,1,255]
    for x in ('unknown','nan','inf','0.5',''):
        try:parse_foreground(x)
        except ValueError:pass
        else:raise AssertionError('bad polarity accepted: '+x)
    g=np.zeros((90,100),bool);g[10:80,15:85]=1
    a=g.copy();a[30:35,30:35]=0;a[4:6,4:6]=1
    b=g.copy();b[10:15:2,15:80:2]=0
    sig=dict(px075=.75,px15=1.5,px3=3,relative005=.25)
    gm,gv,gn,gh=stages(g,sig);pm,pv,pn,ph=stages(a,sig)
    assert gn==1 and gh==0 and pn==2 and ph==1
    d=decomp(gv,pv,'px15');assert abs(d['crofton_closure'])<1e-12 and d['crofton_hole']>0 and d['crofton_component']>0
    assert abs(boundary(g,a,140)['biou_2px']-metrics(g,a)['boundary_iou_2px'])<1e-12
    x,y=controlled(g,'leaf');assert y=='ok' and len(x)==6
    for target in (.95,.98): assert len(set(r['actual_iou'] for r in x if r['target_iou']==target))==1
    with tempfile.TemporaryDirectory() as tmp:
        t=Path(tmp);z=t/'salma.zip';e=t/'efd.zip';rows=[];issues=[];inv=[]
        with zipfile.ZipFile(z,'w') as f:
            for k in range(3):
                base=f'SALMA Benchmark Dataset/Main Dataset/Leaf Images/Species {k}/001';f.writestr(base+'.png',bool_png(g) if k==0 else bool_png(~g) if k==1 else png(g));f.writestr(base+'.jpg',png(g,'JPEG'))
                for method,p in [('Otsu',a),('FAMEeLeS',b),('ColsGrad/SALMA',g)]:f.writestr(f'SALMA Benchmark Dataset/Main Dataset/Leaf Segmentations By Method/{method}/Species {k}/001.png',png(p))
        run_archive(z,'salma',rows,issues,inv);assert len(rows)==9
        base=t/'metrics.csv';pd.DataFrame(rows).to_csv(base,index=False);assert {str(r['reference_foreground']) for r in rows}=={'True','False','255'}
        with zipfile.ZipFile(e,'w') as f:
            f.writestr('data/binarized_image_final_quercus/leaf_01.png',png(g));f.writestr('data/binarized_images_quercus/leaf_01.png',png(a))
        cmd=[sys.executable,str(HERE/'e03.py'),'--baseline',str(base),'--salma',str(z),'--efd',str(e),'--efd-audit','--synthetic','--out',str(t/'out')]
        subprocess.run(cmd,check=True);s=json.loads((t/'out/summary.json').read_text());assert s['accepted_pairs']==9 and s['controlled_rows']==18 and s['external']['same_shape_candidates']==1 and s['status']=='SYNTHETIC_ONLY'
        df=pd.read_csv(t/'out/mechanism_pairs.csv');assert df.px15_crofton_closure.abs().max()<1e-12
        assert len(pd.read_csv(t/'out/stage_metrics.csv'))==9*7
        assert (t/'out/visual_manifest.csv').exists()
        # corrupt one measurement, confirm whole leaf is excluded rather than silently retained
        rr=pd.DataFrame(rows);rr.loc[0,'iou']=.1;rr.to_csv(base,index=False)
        cmd[-1]=str(t/'bad');subprocess.run(cmd,check=True);bad=json.loads((t/'bad/summary.json').read_text());assert bad['excluded_leaves']==1 and bad['accepted_pairs']==6
        # Separate polarity mismatch check with real one-bit PNG decoding.
        rr=pd.DataFrame(rows);rr.loc[0,'pred_foreground']='False';rr.to_csv(base,index=False)
        cmd[-1]=str(t/'bad_polarity');subprocess.run(cmd,check=True);bad=json.loads((t/'bad_polarity/summary.json').read_text());assert bad['excluded_leaves']==1 and bad['accepted_pairs']==6
        assert 'foreground changed' in (t/'bad_polarity/issues.csv').read_text()
    print('MQ-E03-R MIXED BOOLEAN/INTEGER POLARITY END-TO-END PASSED; real pixel replay pending')
if __name__=='__main__':main()
