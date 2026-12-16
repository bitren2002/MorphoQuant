import tempfile, zipfile, io, json, subprocess, sys
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from e02_compat import run_archive
from e05 import control, topology, delete_simple, rank_analysis, sheet_audit, cohort
HERE=Path(__file__).resolve().parent

def png(a,fmt='PNG',boolean=False):
    b=io.BytesIO();Image.fromarray(a.astype(bool) if boolean else a.astype('uint8')*255).save(b,format=fmt);return b.getvalue()

def main():
    y,x=np.indices((120,150));g=((y-60)/45)**2+((x-75)/60)**2<=1;a=g.copy();a[55:59,70:74]=0;b=g.copy();b[15:23,73:77]=0
    rows,au=control(g,'leaf');assert len(rows)==6 and au['status']=='ok';assert all(r['components']==1 and r['hole_area']==0 for r in rows)
    for target in (.95,.98):assert len(set(r['actual_iou'] for r in rows if r['target_iou']==target))==1
    with tempfile.TemporaryDirectory() as tmp:
        t=Path(tmp);z=t/'salma.zip';rows=[];issues=[];inv=[]
        with zipfile.ZipFile(z,'w') as f:
            for k in range(3):
                stem=f'SALMA Benchmark Dataset/Main Dataset/Leaf Images/Species {k}/001';f.writestr(stem+'.png',png(g,boolean=k==0));f.writestr(stem+'.jpg',png(g,'JPEG'))
                for method,p in [('Otsu',a),('FAMEeLeS',b),('ColsGrad/SALMA',g)]:f.writestr(f'SALMA Benchmark Dataset/Main Dataset/Leaf Segmentations By Method/{method}/Species {k}/001.png',png(p))
                sheet=np.pad(g,20);f.writestr(f'SALMA Benchmark Dataset/Main Dataset/Leaf Sheets/Species {k}/sheet_1.png',png(sheet))
        run_archive(z,'salma',rows,issues,inv);assert len(rows)==9
        baseline=t/'metrics.csv';pd.DataFrame(rows).to_csv(baseline,index=False)
        subprocess.run([sys.executable,str(HERE/'e03.py'),'--baseline',str(baseline),'--salma',str(z),'--synthetic','--out',str(t/'e03')],check=True)
        subprocess.run([sys.executable,str(HERE/'e05.py'),'--baseline',str(baseline),'--salma',str(z),'--e03',str(t/'e03'),'--out',str(t/'e05'),'--synthetic','--scan-audit','--reps','20'],check=True)
        s=json.loads((t/'e05/summary.json').read_text());assert s['control_rows']==18 and s['unique_scan_candidates']==3 and s['issues']==0,s
        c=pd.read_csv(t/'e05/controlled_topology.csv');assert (c.components==1).all() and (c.hole_area==0).all()
        assert s['order_rows']==72 and s['resolution_rows']==162
        # Rank resampling has a known reversal removed on a 3-label, 10-leaf fixture.
        data=[]
        for sp in range(3):
            for i in range(10):
                for m in ('Otsu','FAMeLeS','SALMA'):
                    for stage in ('raw','lcc','filled','px075','px15','px3','relative005'):
                        ref=.2+.25*sp;pred=1-ref if stage=='raw' else ref;data.append(dict(group='salma benchmark dataset / main dataset',key=f'{sp}/{i}',species=str(sp),method=m,stage=stage,ref_empty=0,pred_empty=0,ref_c_cv=ref,pred_c_cv=pred,ref_c_crofton=ref,pred_c_crofton=pred))
        rank_analysis(pd.DataFrame(data),t,100);d=pd.read_csv(t/'rank_label_bootstrap.csv');assert (d[d.metric=='reversal_reduction'].estimate==1).all()
    print('MQ-E05 SYNTHETIC END-TO-END PASSED; real image experiments pending')
if __name__=='__main__':main()
