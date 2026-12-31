"""Every 18th Consensus prop from the paired test, from original sources to composite."""
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import json,hashlib
from stages import read
rows=[r for r in read('stage_scores') if r['method']=='consensus']
boxes=read('natural_boxes')
hashes=read('natural_hashes')['consensus']
cols=['first','second','warped','fused','placed','scene']
ids=list(range(0,len(rows),18))
page=Image.new('RGB',(1480,90+len(ids)*280),'#faf7ef')
d=ImageDraw.Draw(page)
def label(x,y,t,size,color='#173f36'):
    d.text((x,y),t,font=ImageFont.truetype('DejaVuSans-Bold.ttf',size),fill=color)
for j,s in enumerate(['Source A','Source B','B warped','Fused','Placed','In scene']):label(18+j*244,10,s,23)
for i,idx in enumerate(ids):
    r=rows[idx];k=r['key'];name=r['kind']
    y=48+i*280
    for j,c in enumerate(cols):
        if c=='scene':
            path=Path('natural/consensus',k+'.png')
            h=hashes[k][0];v=boxes['consensus/'+k][name][0]
        else:
            f,h=r['images'][c];path=Path('stages',f)
            v=r['scores'][c]
        assert hashlib.sha256(path.read_bytes()).hexdigest()==h
        x=16+j*244
        with Image.open(path) as im:page.paste(im.resize((230,230),Image.Resampling.LANCZOS),(x,y+28))
        label(x,y,(name+'  ' if not j else '')+f'{v:.2f}',16,'#286849' if v>=.5 else '#94312f')
label(16,page.height-35,'Detector confidence for the named category   /   Credits in the pair gallery   /   COCO and LVIS CC BY 4.0   /   Photo adaptations CC BY-SA 2.0',14)
page.save('stages.jpg',quality=88)
