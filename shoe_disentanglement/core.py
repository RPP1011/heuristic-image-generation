import json,ctypes as ct,numpy as np
from pathlib import Path
C=ct.CDLL('./render.so')
P=np.ctypeslib.ndpointer(np.float32,flags='C_CONTIGUOUS')
C.batch.argtypes=[ct.c_int,ct.c_int,P,P,P,P,P]
C.metrics.argtypes=[ct.c_int,P,np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS')]
C.batch.restype=C.metrics.restype=None
state=json.load(open('run/history.json'))
models=[dict(np.load('run/'+state['active'][str(c)])) for c in range(6)]
b=np.load('run/bank.npz')
bank=np.concatenate([a.flatten() for s in (32,64) for a in (b[f'c{s}'].T,b[f'w{s}'],b[f'l{s}'])])
names=['Horizontal position','Vertical position','Width','Height','Tilt','Profile bend','Brightness','Red vs blue','Green vs magenta','Contrast','Right-side light','Lower-side light']
cats=['Sneakers','Heels','Ankle boots','Sandals','Tall boots','Flats']
def styles():
 for c,m in enumerate(models):
    for k in range(len(m['mean'])):yield c,k
def params(c,k):
 m=models[c]
 return m['mean'][k],(m['axes'][k]*m['scale'][k,:,None])[::-1].copy()
def render(c,k,z,noise):
 mu,a=params(c,k)
 f=np.ascontiguousarray(mu+z.astype('f')@a)
 n=len(f)
 out=np.empty((n,64,64,3),'f')
 C.batch(n,len(mu),f,bank,np.ascontiguousarray(noise,dtype='f'),models[c]['params'],out)
 return out
def metrics(im):
 q=np.empty((len(im),16))
 C.metrics(len(im),im,q)
 return q
def measure(c,k,z,noise):
 return metrics(render(c,k,z,noise))
