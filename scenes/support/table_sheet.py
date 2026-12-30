"""First three natural captions with a named table and the first controlled table."""
from PIL import Image, ImageDraw, ImageFont
import json
from pathlib import Path
sheet=Image.new('RGB',(1052,1296),'#f9f6ef')
draw=ImageDraw.Draw(sheet)
def label(x,y,s,n,bold=False):
    font=ImageFont.truetype('DejaVuSans'+('-Bold' if bold else '')+'.ttf',n)
    draw.text((x,y),s,font=font,fill='#1c3937')
label(20,12,'Can a table be recognized if the scene layout stays fixed?',26,True)
for i,name in enumerate(['Contact','Solid table','Fit to top','SANA-Sprint']):
    label(20+256*i,57,name,19,True)
for row,(path,k) in enumerate([('',10),('observed/',1),('observed/',2),('observed/',4)]):
    text=json.loads(Path(path+'prompts.json').read_text())[k]['text']
    label(20,94+row*291,text,17)
    for i,method in enumerate(['contact','solid','seat','reference']):
        source=('tables/' if i in [1,2] else '')+path+f'out/{method}/{k:02d}-0.png'
        with Image.open(source) as img:
            sheet.paste(img.convert('RGB').resize((248,248),Image.Resampling.LANCZOS),(20+256*i,122+row*291))
label(20,1261,'First seeds   ·   1024 × 1024 originals   ·   COCO image adaptations CC BY-SA 4.0   ·   See source records',15)
sheet.save('tables.jpg',quality=90)
