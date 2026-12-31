"""Exploratory permutation test and order-sensitive two-phrase control."""
import re,json,zipfile,sys
from pathlib import Path
from plan import read,save,sha
from atlas import terms,quilt,atlas
from trial import draw,render,encode
from paint import printwork
import numpy as np,cv2 as cv
def pairs():
    rows=[]
    for p in read('confirm'):
        # Retain only simple two-noun templates with different modifiers and heads.
        m=re.fullmatch(r'(?:a )?([a-z]+) ([a-z ]+) and (?:a )?([a-z]+) ([a-z ]+)',p['text'])
        if not m:continue
        a,x,b,y=m.groups()
        if a==b or x==y:continue
        t=p['text']
        u=t[:m.start(1)]+b+t[m.end(1):m.start(3)]+a+t[m.end(3):]
        assert terms(t)==terms(u)
        rows.append(dict(index=len(rows),original=p['index'],group=p['group'],before=t,text=u,seeds=p['seeds']))
    return rows
def partition(text,seed):
    scenes=[]
    for j,s in enumerate(text.split(' and ')):
        program=atlas().plan(s,seed+j*937,'atlas')
        im=quilt({'atlas':program})[0]
        scenes.append(cv.resize(im[:,60:180],(512,1024),interpolation=cv.INTER_CUBIC))
    assert len(scenes)==2
    return encode(printwork(np.hstack(scenes).clip(0,255).astype('uint8'),seed))
def produce():
    out={};hh=read('confirm_hashes')
    for m in ['atlas','infill','partition']:
        dest=Path('swap',m);dest.mkdir(parents=True,exist_ok=True)
        rec=out[m]={}
        for p in pairs():
            for j,seed in enumerate(p['seeds']):
                k=f"{p['index']:02d}-{j}";orig=f"{p['original']:02d}-{j}"
                if m=='partition':
                    a=partition(p['before'],seed);b=partition(p['text'],seed)
                    (dest/(k+'a.png')).write_bytes(a)
                else:
                    a=Path('confirm',m,orig+'.png').read_bytes()
                    assert sha(a)==hh[m][orig][0]
                    b=encode(render(draw(p['text'],seed,m)))
                if m=='atlas':assert a==b
                (dest/(k+'.png')).write_bytes(b)
                rec[k]=[sha(a),sha(b)]
        print(m,len(rec),flush=True)
    save('swap/hashes',out)
if __name__=='__main__':
    if '--prepare' in sys.argv:
        Path('swap').mkdir(exist_ok=True)
        save('swap/holdout',pairs())
        print('SWAP',len(pairs()))
    else:produce()
