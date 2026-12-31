"""Compare operator reach on real captions with the controlled color intervention."""
from plan import read,save,sha
from pathlib import Path
import cv2 as cv,numpy as np,sys
from report import interval
from manifest import METHODS
def analyze():
    result={}
    for g in ['fresh','natural','focus','confirm']:
        h=read(g+'_hashes')
        ps=read(g+'_pigment')
        scores={(s['method'],s['key']):s for s in read(g+'_scores')}
        keys=sorted(ps)
        active=[k for k in keys if any('hue' in t['surface'] or 'material' in t['surface'] for t in ps[k]['layers'])]
        new=sorted(k for k in keys if h['infill'][k]!=h['pigment'][k])
        assert all(h['neutral'][k]==h['pigment'][k] for k in keys if k not in active)
        r=result[g]=dict(n=len(keys),active=active,changed=new,
            geometry_change=sum(ps[k]['sources']!=v['sources'] for k,v in read(g+'_infill').items()),
            layout_change=sum(ps[k]['layout']!=v['layout'] for k,v in read(g+'_infill').items()),
            relief_change=sum(h['pigment'][k]!=h['relief'][k] for k in keys))
        if g in ('natural','fresh') and active:
            ix=np.array([int(k[:2]) for k in active])
            for m in ('neutral','infill','fixed','reverse'):
                diff=np.array([scores['pigment',k]['align']-scores[m,k]['align'] for k in active])
                r['active_minus_'+m]=interval(diff,ix)
    save('reach',result)
    print({k:(len(v['active']),len(v['changed'])) for k,v in result.items()})

def sheet():
    from PIL import Image,ImageDraw,ImageFont
    ps=read('confirm');h=read('confirm_hashes')
    canvas=Image.new('RGB',(1580,1900),'#f7f3e9')
    pen=ImageDraw.Draw(canvas)
    def text(x,y,s,n=16):pen.text((x,y),s,font=ImageFont.truetype('DejaVuSans-Bold.ttf',n),fill='#15383b')
    groups=['infill','fixed','pigment','reference']
    for j,m in enumerate(['Infill','Fixed colors','Pigment','SANA-Sprint']):text(12+j*390,10,m,21)
    for i in range(8):
        row=9*i
        y=51+227*i
        text(12,y,ps[row]['text']+'    →    '+ps[row+1]['text'])
        for j,m in enumerate(groups):
            for side in [0,1]:
                k=f'{row+side:02d}-0'
                f=Path('confirm',m,k+'.png');assert sha(f.read_bytes())==h[m][k][0]
                with Image.open(f) as im:canvas.paste(im.resize((188,188),Image.Resampling.LANCZOS),(12+390*j+side*191,y+24))
    text(12,1863,'First seed • Every third pair • Before and after • COCO CC BY 4.0 • Adaptations CC BY-SA 2.0 • Credits in confirm.zip',14)
    canvas.save('edits.jpg',quality=89)
if __name__=='__main__':
    analyze()
    if '--report' not in sys.argv:sheet()
