"""Compare normalized foreground masks with every same-class training mask."""
import sys
from pathlib import Path
import json
import shutil
import cv2 as cv
import numpy as np
from render import sync_playwright, setup, draw

if not Path(__file__).with_name('generate.py').exists():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from generate import Generator


class Capture(Generator):
    def synthesize(self, *args):
        result = super().synthesize(*args)
        self.mask = result[1] >= .5
        return result


def normalize(mask):
    mask = mask.astype('uint8')
    x,y,w,h = cv.boundingRect(mask)
    assert w*h
    return cv.resize(mask[y:y+h,x:x+w]*255,(128,128),interpolation=cv.INTER_AREA)>=128


def scores(query, ids, reference, source):
    query = normalize(query)
    both = np.stack((query,query[:,::-1]))[:,None,:,:]
    similarity = ((reference & both).sum((2,3))/(reference | both).sum((2,3))).max(0)
    own = np.isin(ids, source)
    return dict(best=float(similarity.max()), closest=ids[similarity.argmax()],
                donor=float(similarity[own].max()), other=float(similarity[~own].max()))


def main():
    bank = Capture()
    rows = []
    with sync_playwright() as pw:
        b=pw.chromium.launch(executable_path=shutil.which('chromium-headless-shell'))
        page=setup(b)
        for i,line in enumerate(Path('ge.jsonl').read_text().splitlines()):
            obj=json.loads(line)
            if obj['tag']!='single_object':
                continue
            for j in range(4):
                seed=40931+4*i+j
                data,program,_=draw(page,obj['prompt'],seed,True,True)
                a,=program
                assert len(set(a['ids']))==2
                if j==0:
                    ids = bank.groups[a['name']]
                    assert len(ids)==40
                    reference = np.stack([normalize(bank.layer(k)[1]>127) for k in ids])
                alpha=cv.imdecode(np.frombuffer(data,np.uint8),-1)[:,:,3]>=128
                _,(record,)=bank.render(obj['prompt'],seed)
                assert record['name']==a['name']
                rows.append(dict(i=i,seed=seed,vector=scores(alpha,ids,reference,a['ids']),
                                 blend=scores(bank.mask,ids,reference,record['sources'])))
            if i%10==0:
                print(i,flush=True)
        b.close()
    assert len(rows)==320
    Path('overlap.json').write_text(json.dumps(rows)+'\n')
    for name in ('vector','blend'):
        print(name,np.percentile([r[name]['best'] for r in rows],[10,50,90]))


if __name__=='__main__':
    main()
