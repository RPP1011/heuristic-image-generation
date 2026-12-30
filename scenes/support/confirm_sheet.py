"""First four prompts of the independent table check."""
from PIL import Image, ImageDraw, ImageFont
import json
from pathlib import Path
sheet=Image.new('RGB',(1052,1296),'#f9f6ef')
draw=ImageDraw.Draw(sheet)
def label(x,y,s,n,bold=False):
    font=ImageFont.truetype('DejaVuSans'+('-Bold' if bold else '')+'.ttf',n)
    draw.text((x,y),s,font=font,fill='#1c3937')
label(20,12,'Fresh captions mentioning tables · first four in sequence',26,True)
for i,name in enumerate(['Contact','Solid table','Fit to top','SANA-Sprint']):
    label(20+256*i,57,name,19,True)
for row,(path,k) in enumerate([('confirm/',k) for k in range(4)]):
    text=json.loads(Path(path+'prompts.json').read_text())[k]['text']
    label(20,94+row*291,text,min(17,int(1670/len(text))))
    for i,method in enumerate(['contact','solid','seat','reference']):
        source=path+f'out/{method}/{k:02d}-0.png'
        with Image.open(source) as img:
            sheet.paste(img.convert('RGB').resize((248,248),Image.Resampling.LANCZOS),(20+256*i,122+row*291))
label(20,1261,'First seeds   ·   1024 × 1024 originals   ·   COCO image adaptations CC BY-SA 4.0   ·   See source records',15)
sheet.save('confirm.jpg',quality=90)
