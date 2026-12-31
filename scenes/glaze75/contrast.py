"""Regenerate analysis and bundle the paired color follow-up."""
from report import read,interval
from plan import save,sha
from pathlib import Path
import numpy as np,sys,zipfile
def measure(g):
    p='study/'+g+'/'
    scores=read(p+'natural_scores')
    h=read(p+'natural_hashes')
    ps=read(g)
    r={(v['method'],v['key']):v for v in scores}
    keys=[f'{i:02d}-{j}' for i in range(len(ps)) for j in (0,1)]
    assert len(r)==len(scores)==len(keys)*2
    out={};data={}
    for m in ('glaze','pigment'):
        if g=='natural' and m=='glaze':assert h[m]==read('natural_hashes')[m]
        assert set(keys)==set(h[m])
        if '--report' not in sys.argv:
            for k in keys:assert sha(Path(p,'natural',m,k+'.png').read_bytes())==h[m][k][0]
        margin=np.array([r[m,k]['swap_margin'] for k in keys]).reshape(-1,2,2)
        both=(margin>0).all(1)
        data[m]=dict(both=both.mean(1),prefer=(margin>0).mean((1,2)),margin=margin.mean((1,2)),
                     aesthetic=np.array([r[m,k]['aesthetic'] for k in keys]).reshape(-1,4).mean(1),
                     hit=np.array([r[m,k]['rank']==1 for k in keys]).reshape(-1,4).mean(1))
        out[m]=dict(both=int(both.sum()),prefer=int((margin>0).sum()),cases=len(keys),
            top=sum(r[m,k]['rank']==1 for k in keys),aesthetic=round(float(data[m]['aesthetic'].mean()),5))
    out['changed']=sum(h['glaze'][k]!=h['pigment'][k] for k in keys)
    out['delta']={f:interval(v-data['glaze'][f],np.arange(len(v))) for f,v in data['pigment'].items()}
    return out
def sheet():
    from PIL import Image,ImageDraw,ImageFont
    im=Image.new('RGB',(1330,1620),'#f6f4ed')
    def label(x,y,s,size=16):ImageDraw.Draw(im).text((x,y),s,font=ImageFont.truetype('DejaVuSans-Bold.ttf',size),fill='#163834')
    for j,s in enumerate(['Glaze','Pigment','Glaze · swapped','Pigment · swapped']):label(20+j*326,16,s,20)
    for row,(g,i) in enumerate([('natural',6),('extra',0),('extra',16),('extra',32)]):
        y=54+row*381
        h=read('study/'+g+'/natural_hashes')
        ps=read(g)
        for j,m in enumerate(['glaze','pigment']*2):
            k=f'{i+j//2:02d}-0'
            f=Path('study',g,'natural',m,k+'.png')
            assert sha(f.read_bytes())==h[m][k][0]
            x=20+j*326
            if j%2==0:label(x,y,ps[i+j//2]['text'])
            with Image.open(f) as a:im.paste(a.resize((314,314),Image.Resampling.LANCZOS),(x,y+32))
    label(20,1570,'Development example followed by every eighth confirmation pair · Seed A · Attribution in follow.zip',15)
    im.save('binding.jpg',quality=90)
    with zipfile.ZipFile('follow.zip','w') as z:
        for g in ('natural','extra'):
            for f in ('natural_hashes.json','natural_scores.json'):
                path=f'study/{g}/{f}'
                z.writestr(zipfile.ZipInfo(path),Path(path).read_bytes(),compress_type=zipfile.ZIP_DEFLATED)
        for name in ['FLUENT-LICENSE.txt','sources.json','extra_sources.json']:
            z.writestr(zipfile.ZipInfo('credits/'+name),Path(name).read_bytes(),compress_type=zipfile.ZIP_DEFLATED)
if __name__=='__main__':
    save('contrast',{g:measure(g) for g in ('natural','extra')})
    if '--report' not in sys.argv:sheet()
