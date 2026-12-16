#!/usr/bin/env python3
"""Synthetic masks + table-only feature and calibration tests. No public data required."""
import tempfile, io, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from e08b import (features,labels,ranking,threshold,fit_lr,pure_measure,replay,screen,pol,STAGES,KEY)

def png(a,boolean=False):
 b=io.BytesIO();Image.fromarray(a if boolean else a.astype('uint8')*255).save(b,format='PNG');return b.getvalue()

def main():
 yy,xx=np.indices((100,130));a=((xx-65)/40)**2+((yy-50)/30)**2<1;a[48:51,60:63]=False;a[5:7,5:7]=True
 assert pol('True')==1 and pol('False')==0 and pol('255.0')==255
 raw,sm=pure_measure(a);assert raw[0]>0 and sm[0]>0 and raw[1]!=sm[1]
 with tempfile.TemporaryDirectory() as tmp:
  p=Path(tmp);sp='SALMA Benchmark Dataset/Main Dataset/Leaf Segmentations By Method/Otsu/Test/test_0.png';ep='data/binarized_images_quercus/S0001_01_otsu.png'
  sk='salma benchmark dataset / main dataset / test / test_0';ek='data / quercus / s0001_01'
  for fn,name,b in [('s.zip',sp,True),('e.zip',ep,False)]:
   with zipfile.ZipFile(p/fn,'w') as z:z.writestr(name,png(a,b))
  pd.DataFrame([dict(dataset='salma',key=sk,method='Otsu',prediction=sp,height=100,width=130,pred_foreground='True')]).to_csv(p/'base.csv',index=False)
  pd.DataFrame([dict(key=ek,status='documented_frame_supported',prediction=ep,pred_shape='(100, 130)',pred_foreground='255')]).to_csv(p/'frame.csv',index=False)
  rows=[]
  for ds,key,method,group in [('SALMA',sk,'Otsu','salma benchmark dataset / main dataset'),('EFD',ek,'EFD_auto_Otsu','quercus')]:
   row=dict(dataset=ds,key=key,method=method,group=group,ref_p_crofton=raw[1]*.8,ref_p_cv=raw[2]*.8,original_iou=.95)
   for st in STAGES:
    row[st+'_pred_area']=raw[0];row[st+'_pred_p_crofton']=raw[1]*(1 if st=='raw' else .9);row[st+'_pred_p_cv']=raw[2]*(1 if st=='raw' else .9);row[st+'_pred_empty']=0
   rows.append(row)
  d=pd.DataFrame(rows);paths={'baseline':p/'base.csv','frame':p/'frame.csv'};archives={'SALMA':p/'s.zip','EFD':p/'e.zip'}
  z=replay(d,paths,archives,p,0);assert len(z)==2 and np.allclose(z.pure_p_crofton,sm[1]);assert np.allclose(z.pure_p_cv,sm[2])
  f=features(z);assert np.allclose(f['MMQA-TS'],f['MMQA-T']+f['S-after-T']);assert np.allclose(f['MMQA-S'],(raw[1]-sm[1])/raw[1])
  zz=z.copy();zz.ref_p_crofton*=2;zz.ref_p_cv*=2;zz.original_iou=0.;zz.key='changed';zz.method='changed';assert np.array_equal(features(z),features(zz));assert not np.allclose(labels(z,'crofton'),labels(zz,'crofton'))
  bad=d.copy();bad.loc[0,'raw_pred_area']+=100
  try:replay(bad,paths,archives,p,0)
  except ValueError as e:assert 'replay failed' in str(e)
  else:raise AssertionError('replay accepted corrupt raw metric')
  assert len(pd.read_csv(p/'issues.csv'))==1
 y=np.array([0,0,1,1],bool);s=np.array([0,1,2,3]);assert ranking(y,s)==(1.,1.);assert ranking(y,np.ones(4))==(.5,.5)
 assert np.isnan(threshold(y,s));t=threshold(np.ones(10,bool),np.arange(10));assert t==1
 assert screen(y,s>=2,np.array([1,2,15,20]))['recall']==1
 lr=fit_lr(s[:,None],y);assert np.all(np.diff(lr(s[:,None]))>0)
 print('MQ-E08B SYNTHETIC REPLAY / FEATURE INVARIANCE / METRIC TESTS PASSED; real pixels pending')
if __name__=='__main__':main()
