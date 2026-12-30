"""Downsample the first four prompt pairs without selecting results."""
import json
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont

sheet=Image.new('RGB',(1104,1288),'#faf8f2')
d=ImageDraw.Draw(sheet)


def label(x,y,s,size,bold=False):
    font=ImageFont.truetype('DejaVuSans'+('-Bold' if bold else '')+'.ttf',size)
    d.text((x,y),s,fill='#173530',font=font)


label(30,17,'What changes when two objects trade halves?',35,True)
label(31,66,'First four prompts   /   Identical seed and deformation within each row',21)
for x,t in enumerate(['A + A','B + B','A + B','B + A']):
    label(32+x*264,111,t,23,True)
credits=json.loads(Path('credits.json').read_text())
draws=json.loads(Path('single_draws.json').read_text())
out={}
for i in range(4):
    program=draws[i*4]['program'][0]
    for j in range(4):
        path=Path('runs')/('intact' if j<2 else 'swapped')/f'{i:05d}'/'samples'/f'{j%2:05d}.png'
        sheet.paste(Image.open(path).resize((254,254), Image.Resampling.LANCZOS),(30+264*j,151+264*i))
    out[program['name']]=[credits[str(k)] for k in program['ids']]
label(31,1211,'Bench, cow, bicycle, clock   /   1024 × 1024 vector renders shown at 254 px',20)
label(31,1247,'COCO adaptations · CC BY-SA 4.0 · Original photographers and licenses in sample_sources.json',16)
sheet.save('vector_samples.jpg',quality=94)
Path('sample_sources.json').write_text(json.dumps(out,indent=2)+'\n')
