"""Export fixed PCA and GMM tensors from the archived code.pt without torch or pickle."""
import zipfile,hashlib,numpy as np,sys
from pathlib import Path
p=Path(sys.argv[1])
assert hashlib.sha256(p.read_bytes()).hexdigest()=='1c969b42a3b6610a9975ef721b20bffc29f18223a5aef9a7a2599ebd0541d7c0'
z=zipfile.ZipFile(p)
spec={'coef':(142,992),'bias':(992,),'mu':(992,120),'var':(992,120),'prior':(992,),'w':(128,62),'b':(62,),'v':(128,40),'r':(40,),'off':(18,),'sig':(18,)}
a={k:np.frombuffer(z.read(next(n for n in z.namelist() if n.endswith('/data/'+str(i)))),dtype='<f2' if i==0 else '<f4').reshape(shape) for i,(k,shape) in enumerate(spec.items())}
for k in ("w","v"):
    a[k]=a[k].reshape(-1,128).T.copy()
    gram=a[k].T@a[k]
    assert np.max(np.abs(gram-np.diag(np.diag(gram))))<.001
print(a['off'],a['sig'])
print(np.max(abs(a['coef'][:71].T-(a['mu'][:,:71]/a['var'][:,:71]).astype('f2'))))
print(np.max(abs(a['coef'][71:].T-(-.5/a['var'][:,:71]).astype('f2'))))
np.savez_compressed('encoder.npz',**{k:v for k,v in a.items() if k not in ('mu','var','prior')})
