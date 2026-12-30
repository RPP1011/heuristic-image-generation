"""Rebuild training arrays from the user's earlier standalone study or sklearn."""
import sys, json, base64, io
from pathlib import Path
import numpy as np
from PIL import Image

def photos(path):
    bands=json.loads(Path(path).read_text().split('const db=')[1].splitlines()[0].rstrip(';'))['bands']
    names=bands['names']
    photos={n:[] for n in names}
    for group in bands['levels']:
        for b in group:
            photos[b['category']].append(b)
    rng=np.random.default_rng(222)
    x,y,test,ids=[],[],[],[]
    for i,n in enumerate(names):
        for j,k in enumerate(rng.permutation(len(photos[n]))):
            b=photos[n][k]
            src=Image.open(io.BytesIO(base64.b64decode(b['bytes']))).convert('RGB')
            w,h=src.size
            for left in [0,w-h]:
                x.append(np.asarray(src.crop((left,0,left+h,h)).resize((36,36),Image.Resampling.LANCZOS)))
                y.append(i);test.append(j<4);ids.append(b['id'])
    Path('credits.json').write_text(json.dumps(bands['credits'],indent=1))
    return x,y,test,ids,names

def digits():
    from sklearn.datasets import load_digits
    from sklearn.model_selection import train_test_split
    data=load_digits()
    x=np.stack([np.asarray(Image.fromarray(np.uint8(a*255/16)).resize((36,36),Image.Resampling.BICUBIC)) for a in data.images])
    holdout=train_test_split(np.arange(len(x)),test_size=.2,stratify=data.target,random_state=222)[1]
    return np.repeat(x[...,None],3,-1),data.target,np.isin(np.arange(len(x)),holdout),np.arange(len(x)),list('0123456789')

if __name__=='__main__':
    kind=sys.argv[1]
    x,y,test,ids,names=photos(sys.argv[2]) if kind=='photos' else digits()
    test=np.array(test);ids=np.array(ids)
    assert not set(ids[test]).intersection(ids[~test])
    print(kind,len(x),test.sum(),len(set(ids)))
    np.savez(kind+'.npz',x=x,y=y,test=test,ids=ids,names=names)
