#!/usr/bin/env python3
"""Actual synthetic pixel replay tests; no original data required."""
import io, tempfile, zipfile
from pathlib import Path
from PIL import Image
import numpy as np
import pandas as pd
import audit as a
import e08b as e


def png(mask,boolean):
    b=io.BytesIO();Image.fromarray(mask if boolean else mask.astype('uint8')*255).save(b,format='PNG');return b.getvalue()


def main():
    yy,xx=np.indices((100,130));m=((xx-65)/40)**2+((yy-50)/30)**2<1
    m[48:51,60:63]=False;m[5:7,5:7]=True
    # Test shape, holes, satellite and background extension as historical union crops.
    v=a.fixed_measure(m)
    for pad in [14,21,37]:
        old=a.fixed_measure(np.pad(m,((7,19),(13,29))),pad=pad,crop=False)
        assert all(a.compare_stage(old[s],v[s])[1] for s in e.STAGES)
    tiny=np.zeros((25,25),bool);tiny[10:12,10:12]=1
    assert a.fixed_measure(tiny)['px3'][3]==1
    assert a.compare_stage([100,20.,21.,0],[100,20.+1e-12,21.,0])==(False,True)
    assert a.compare_stage([100,20.,21.,0],[101,20.,21.,0])==(False,False)
    # ZIP path verification and complete per-stage replay, including binary PNG polarity.
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp);sp='SALMA Benchmark Dataset/Main Dataset/Leaf Segmentations By Method/Otsu/Test/test_0.png';ep='data/binarized_images_quercus/S0001_01_otsu.png'
        sk='salma benchmark dataset / main dataset / test / test_0';ek='data / quercus / s0001_01'
        for fn,name,b in [('s.zip',sp,True),('e.zip',ep,False)]:
            with zipfile.ZipFile(p/fn,'w') as z:z.writestr(name,png(m,b))
        pd.DataFrame([dict(dataset='salma',key=sk,method='Otsu',prediction=sp,height=100,width=130,pred_foreground='True')]).to_csv(p/'base.csv',index=False)
        pd.DataFrame([dict(key=ek,status='documented_frame_supported',prediction=ep,pred_shape='(100, 130)',pred_foreground='255')]).to_csv(p/'frame.csv',index=False)
        rows=[];raw,pure=e.pure_measure(m)
        for ds,key,method,group,name in [('SALMA',sk,'Otsu',e.MAIN,sp),('EFD',ek,'EFD_auto_Otsu','quercus',ep)]:
            r=dict(dataset=ds,key=key,method=method,group=group,prediction=name,ref_p_crofton=raw[1]*.8,ref_p_cv=raw[2]*.8,original_iou=.95,pure_area=pure[0],pure_p_crofton=pure[1],pure_p_cv=pure[2],pure_empty=0)
            for st in e.STAGES:
                for field,value in zip(a.FIELDS,v[st]):r[st+'_'+field]=value
            rows.append(r)
        d=pd.DataFrame(rows);paths={'baseline':p/'base.csv','frame':p/'frame.csv'};archives={'SALMA':p/'s.zip','EFD':p/'e.zip'}
        q=p/'valid';q.mkdir();new,check=a.replay(d,paths,archives,q);assert len(check)==12 and check.within_tolerance.all()
        assert a.feature_compare(d,new,q)==0
        # Reference-label/metadata perturbation does not change prediction-only features.
        d2=new.copy();d2.ref_p_crofton*=2;d2.ref_p_cv*=2;d2.original_iou=0.;d2.key='changed';d2.method='changed'
        for est in ['crofton','cv']:assert np.array_equal(e.features(d2,est),e.features(new,est))
        # A historical stage discrepancy is reported, not discarded or masked.
        bad=d.copy();bad.loc[0,'px15_pred_p_crofton']+=10
        q=p/'mismatch';q.mkdir();n,c=a.replay(bad,paths,archives,q);assert (~c.within_tolerance).sum()==1;assert a.feature_compare(bad,n,q)>0
        # A raw mismatch stops evaluation, since the reference-relative labels are frozen.
        bad=d.copy();bad.loc[0,'raw_pred_area']+=1
        q=p/'invalid';q.mkdir()
        try:a.replay(bad,paths,archives,q)
        except ValueError as exc:assert 'incomplete replay' in str(exc)
        else:raise AssertionError('accepted bad raw anchor')
        assert len(pd.read_csv(q/'issues.csv'))==1
    assert e.threshold(np.ones(10,bool),np.arange(10))==1
    print('R2 SYNTHETIC PIXEL / ZIP PATH / STAGE DIFFERENCE / RAW REJECTION / FEATURE INVARIANCE TESTS PASSED')
if __name__=='__main__':main()
