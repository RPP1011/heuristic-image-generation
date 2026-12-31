"""Display every positive class detection surviving deletion of all matching planned layers."""
from stages import read
from PIL import Image, ImageDraw, ImageFont
from pathlib import Path
import hashlib,io
boxes=read('natural_boxes')
hashes=read('natural_hashes')
rows=[]
for s,r in zip(read('stage_scores'),read('omit_scores')):
    if s['method']!='consensus':continue
    k=s['key']
    score,b=boxes['consensus/'+k][s['kind']]
    mode='all' if s['count']>1 else 'main'
    remaining=r['scores'][mode]
    if min(score,remaining)<.5:continue
    rows.append((s,r,k,score,mode,remaining))
assert len(rows)==read('omission')['consensus']['all_removed']
w=168
out=Image.new('RGB',(4*368,70+212*((len(rows)+3)//4)),'#f8f5ed')
def label(x,y,t,n=15):ImageDraw.Draw(out).text((x,y),t,font=ImageFont.truetype('DejaVuSans-Bold.ttf',n),fill='#163941')
def put(x,y,path,h):
    b=path.read_bytes()
    assert hashlib.sha256(b).hexdigest()==h
    with Image.open(io.BytesIO(b)) as im:out.paste(im.resize((w,w),Image.Resampling.LANCZOS),(x,y))
label(12,7,'Original  /  All planned layers of the named category removed',22)
label(12,37,'Every Consensus case with a detection in both images. The numbers are classifier confidences. Photo credits in the two-category gallery.',15)
for i,(s,r,k,score,mode,remaining) in enumerate(rows):
    x=12+i%4*368;y=65+i//4*212
    label(x,y,k+'   '+s['kind']+'    '+f'{score:.2f}  /  {remaining:.2f}')
    put(x,y+24,Path('natural/consensus',k+'.png'),hashes['consensus'][k][0])
    name,h=r['images'][mode]
    put(x+w+4,y+24,Path('omitted',name),h)
out.save('absence.jpg',quality=88)
