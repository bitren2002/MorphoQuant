#!/usr/bin/env python3
"""Synthetic example; not a scientific result or benchmark test."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent/'MorphoQuant_MQ_E08B_Lite'))
from e08b import pure_measure
Y,X=np.mgrid[:120,:120]; a=np.arctan2(Y-60,X-60); r=np.hypot((Y-60)/45,(X-60)/30)
mask=r<1+.04*np.sin(28*a)
raw,probe=pure_measure(mask)
for name,i in [('Crofton',1),('OpenCV',2)]:
    p0,p1=raw[i],probe[i]; print(f'{name}: P0={p0:.6f}, probe={p1:.6f}, MMQA-S={(p0-p1)/p0:.6f}')
