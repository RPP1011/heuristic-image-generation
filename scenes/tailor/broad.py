"""Descriptive split of broad outcomes by person and visibility in the plan."""
from report import read,interval
from pathlib import Path
import json,numpy as np

def audit():
    traces=read("fresh_trace")['tailor']
    boxes=read("fresh_presence")
    hashes=read("fresh_hashes")
    scores=read("fresh_scores")
    out={}
    keys=sorted(traces)
    groups=np.arange(len(keys))//2
    rows=np.array([bool(traces[k]) for k in keys])
    out['changed']=sum(hashes['tailor'][k][0]!=hashes['perch'][k][0] for k in keys)
    def measure(m):
        s={r['key']:r for r in scores if r['method']==m}
        return np.array([[s[k]['rank']==1,s[k]['align'],s[k]['aesthetic']] for k in keys],float)
    for other in ['perch','reference']:
        delta=measure('tailor')-measure(other)
        z=out['tailor_minus_'+other]={}
        for name,values in zip(['caption','align','aesthetic'],delta.T):
            z[name+'_active']=interval(values[rows],groups[rows],True)
        for part in ['person','other','multi']:
            paired=[];ids=[]
            for k in keys:
                if 'tailor/'+k not in boxes:continue
                a=boxes['tailor/'+k];b=boxes[other+'/'+k]
                if part=='multi':
                    if len(a)>1:
                        paired.append(int(min(a.values())>=.5)-int(min(b.values())>=.5))
                        ids.append(int(k[:2]))
                else:
                    for name in a:
                        if (name=='person')==(part=='person'):
                            paired.append(int(a[name]>=.5)-int(b[name]>=.5))
                            ids.append(int(k[:2]))
            z[part]=interval(paired,ids)
    print(out)
    Path('broad.json').write_text(json.dumps(out,indent=2)+'\n')

def sheet():
    from PIL import Image,ImageDraw,ImageFont
    import hashlib
    traces=read('fresh_trace')['tailor']
    hashes=read('fresh_hashes')
    prompts=read('holdout')
    result=Image.new('RGB',(850,1930),'#f7f4ee')
    d=ImageDraw.Draw(result)
    def label(x,y,t,s=17):d.text((x,y),t,fill='#163e3c',font=ImageFont.truetype('DejaVuSans-Bold.ttf',s))
    for j,name in enumerate(['Perch','Tailor','SANA-Sprint']):label(20+274*j,10,name,20)
    indices=[]
    for start in (0,48):
        pool=range(start,start+48)
        indices.extend([next(i for i in pool if not traces[f'{i:02d}-0'])]+[i for i in pool if traces[f'{i:02d}-0']][:2])
    for r,i in enumerate(indices):
        k=f'{i:02d}-0'
        y=48+305*r
        label(20,y,prompts[i]['text'])
        for j,m in enumerate(['perch','tailor','reference']):
            path=Path('fresh',m,k+'.png')
            assert hashlib.sha256(path.read_bytes()).hexdigest()==hashes[m][k][0]
            with Image.open(path) as im:
                tile=im.convert("RGB").resize((262,262),Image.Resampling.LANCZOS)
                result.paste(tile,(20+274*j,y+31))
    label(20,1890,'First seeds · COCO and Quick, Draw! CC BY 4.0 · Photos BY and BY-SA 2.0 · See gallery',14)
    result.save('broad.jpg',quality=86)
if __name__=='__main__':
    import sys
    audit()
    if '--sheet' in sys.argv:sheet()
