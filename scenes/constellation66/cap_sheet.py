"""Selected diagnostic examples for the exploratory comparison. Include their source credits."""
from PIL import Image,ImageFont,ImageDraw
from plan import read,save
from pathlib import Path
out=Image.new('RGB',(1120,2540),'#f5f3ec')
def label(x,y,t,size):ImageDraw.Draw(out).text((x,y),t,font=ImageFont.truetype('DejaVuSans-Bold.ttf',size),fill='#173536')
methods=['vista','guard','cap','reference']
for j,m in enumerate(methods):label(20+j*275,10,'SANA-Sprint' if m=='reference' else m.title(),23)
ids=set()
for y,(g,i) in enumerate([('natural',2),('natural',24),('natural',33),('natural',41),('fresh',49),('fresh',60),('focus',0),('focus',16)]):
    k=f'{i:02d}-0'
    p=read('holdout' if g=='fresh' else g)[i]
    for l in read(g+'_guard')[k]['layers']:
        if 'figure' not in l:ids.update(l['images'])
    label(20,53+y*307,p['text'][:105],16)
    for j,m in enumerate(methods):
        with Image.open(Path(g,m,k+'.png')) as im:out.paste(im.resize((260,260),Image.Resampling.LANCZOS),(20+j*275,81+y*307))
label(20,2510,'Selected diagnostic cases. COCO and LVIS annotations CC BY 4.0. Heuristic adaptations CC BY-SA 2.0. See cap_sources.json.',14)
out.save('cap.jpg',quality=89)
rows=[r for r in read('sources')+read('extra_sources') if r['image'] in ids]
assert {r['image'] for r in rows}==ids
save('cap_sources',rows)
