import argparse,hashlib,os
from pathlib import Path
import requests
NAME='SALMA Benchmark Dataset.zip'
MD5='1362e7edecc4b4e5dd564e0e5cb6550c'
URL='https://zenodo.org/records/18090525/files/SALMA%20Benchmark%20Dataset.zip?download=1'
def digest(p,alg='md5'):
 h=hashlib.new(alg)
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(2**20),b''): h.update(b)
 return h.hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('data/raw'));p.add_argument('--verify-only',action='store_true');a=p.parse_args();dest=a.root/'salma'/NAME;dest.parent.mkdir(parents=True,exist_ok=True)
 if not dest.exists() and not a.verify_only:
  tmp=dest.with_suffix('.part'); n=0
  with requests.get(URL,stream=True,timeout=(30,120)) as r:
   r.raise_for_status()
   with tmp.open('wb') as f:
    for b in r.iter_content(2**20):
     if b:f.write(b);n+=len(b)
     if n//(100*2**20)!=(n-len(b))//(100*2**20): print(f'{n/2**20:.0f} MiB',flush=True)
  if digest(tmp)!=MD5: raise SystemExit('MD5 mismatch; .part retained')
  tmp.rename(dest)
 if not dest.is_file() or digest(dest)!=MD5: raise SystemExit('SALMA missing or MD5 mismatch')
 print('SALMA official MD5 VERIFIED',dest)
 print('Optional external dataset: https://doi.org/10.5061/dryad.6t1g1jxdh ; place data.zip in',a.root/'efd')
if __name__=='__main__':main()
