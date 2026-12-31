"""Pixel test for the new color intervention and the previous controlled set."""
from plan import read,save
from pathlib import Path
from scope import ARMS
from PIL import Image
import numpy as np
def evaluate():
    out={}
    for g in ['contrast','focus']:
        for m in list(ARMS)+(['reference'] if g=='contrast' else []):
            rows={}
            for i in range(0,16 if g=='contrast' else 96,2):
                for j in range(2):
                    k=f'{i:02d}-{j}'
                    def image(n):
                        with Image.open(Path(g,m,f'{n:02d}-{j}.png')) as pic:
                            return np.array(pic.convert('RGB'),dtype=np.int16)
                    d=image(i)-image(i+1)
                    right=np.max(np.abs(d[:,512:]),axis=2)
                    rows[k]=dict(exact=bool(not np.any(right)),fraction=float(np.mean(right>12)),
                         color=float((d[:,:512,0]-d[:,:512,2]).mean()))
            out[g+'/'+m]=rows
            print(g,m,sum(v['exact'] for v in rows.values()),sum(v['color']>8 and v['fraction']<.01 for v in rows.values()),len(rows))
    save('edits',out)
    print('EDITED')
if __name__=='__main__':evaluate()