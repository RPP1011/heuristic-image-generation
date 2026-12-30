"""Post-hoc diagnostic for bias toward separated, front-facing objects."""
import json
import tarfile
from pathlib import Path
from measures import spatial


def relaxed(s,r):
    if not s['both']:return False
    x,y=s['dx'],s['dy']
    return dict(left=x<-.12,right=x>.12,above=y<-.12,below=y>.12,
                beside=abs(x)>.3 and s['touch']<.65,
                inside=s['cover']>.27 and abs(x)<.65 and abs(y)<.7,
                on=abs(x)<.8 and -1.3<y<0,
                ride=abs(x)<.8 and y<0 and s['touch']>.02,
                hold=s['touch']>.02)[r]


def main():
    with tarfile.open('results.tgz') as f:
        boxes=json.load(f.extractfile('detections.json'))
    prompts=json.loads(Path('prompts.json').read_text())
    out={}
    for m in ['legacy','flat','learned','rules','plan','reference']:
        cases=[]
        for p in prompts[:32]:
            a,r,b=p['expected']
            for j in range(2):
                k=f"{p['index']:02d}-{j}"
                s=spatial(boxes[m+'/'+k],p['expected'])
                cases.append(dict(key=k,**s,loose=relaxed(s,r)))
        cells={}
        for k,subset in [('all',cases),('side',cases[:24]),('contact',cases[24:48]),('action',cases[48:])]:
            cells[k]=dict(n=len(subset),strict=sum(c['passed'] for c in subset),
                          loose=sum(c['loose'] for c in subset),both=sum(c['both'] for c in subset))
        out[m]=dict(summary=cells,cases=cases)
        print(m,cells)
    Path('diagnostic.json').write_text(json.dumps(out,indent=1)+'\n')


if __name__=='__main__':
    main()
