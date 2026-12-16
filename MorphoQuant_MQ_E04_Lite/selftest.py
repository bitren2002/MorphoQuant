import json, io, tempfile, zipfile, subprocess, sys
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from e04 import index, frame_check
HERE=Path(__file__).resolve().parent

def png(a):
    b=io.BytesIO(); Image.fromarray(a.astype('uint8')*255).save(b,format='PNG');return b.getvalue()

def main():
    y,x=np.indices((150,200));g=((y-75)/55)**2+((x-100)/75)**2<=1;p=g.copy();p[70:74,90:95]=False
    with tempfile.TemporaryDirectory() as tmp:
        t=Path(tmp);z=t/'data.zip';
        with zipfile.ZipFile(z,'w') as f:
            for i in range(1,5):
                stem=f'leaf_{i:02d}'; pre='data/';group='quercus';meta={'source':{'image_id':'leaf','roi_index':i},'rotation':{'angle_deg':20,'rotated_size':[200,150]},'roi':{'bbox_ymin_ymax_xmin_xmax':[0,150,0,200]},'binarization':{'method':'Otsu','manually_edited':True},'processing_history':[{'step':'rotation'}]}
                f.writestr(f'{pre}binarized_image_final_{group}/{stem}.png',png(g));f.writestr(f'{pre}binarized_images_{group}/{stem}_otsu.png',png(p if i!=3 else p[:-1]));f.writestr(f'{pre}rotated_images_{group}/{stem}.png',png(g));f.writestr(f'__MACOSX/{pre}binarized_image_final_{group}/._{stem}.png',b'junk')
                if i==2:meta['source']['roi_index']=99
                if i!=4:f.writestr(f'{pre}metadata_{group}/{stem}.json',json.dumps(meta))
                f.writestr(f'{pre}contour_{group}/{stem}.csv','x,y\n100,20\n100,130\n')
        subprocess.run([sys.executable,str(HERE/'e04.py'),'--efd',str(z),'--out',str(t/'out'),'--synthetic'],check=True)
        s=json.loads((t/'out/summary.json').read_text());assert s['filename_candidates']==4 and s['measured']==1 and s['issues']==3 and s['status']=='SYNTHETIC_ONLY',s
        d=pd.read_csv(t/'out/mechanism_pairs.csv');assert d.px3_crofton_closure.abs().max()<1e-12 and d.px3_crofton_hole.iloc[0]>0
        assert len(pd.read_csv(t/'out/stage_metrics.csv'))==7
        e=pd.read_csv(t/'out/issues.csv');assert e.reason.str.contains('source_or_roi_id').any() and e.reason.str.contains('mask_shape_mismatch').any() and e.reason.str.contains('missing_or_duplicate_metadata').any()
    print('MQ-E04 SYNTHETIC END-TO-END PASSED; real metadata/pixels pending')
if __name__=='__main__':main()
