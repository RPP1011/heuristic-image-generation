from PIL import Image,ImageDraw,ImageFont
import json
from pathlib import Path
methods=['contact','flat','block','transfer','fitted']
from io import BytesIO
import tarfile

def main():
    prompts=json.loads(Path('prompts.json').read_text())
    page=Image.new('RGB',(1304,1573),'#f9f6ef')
    draw=ImageDraw.Draw(page)
    def label(x,y,s,n,bold=False):
        font=ImageFont.truetype('DejaVuSans'+('-Bold' if bold else '')+'.ttf',n)
        draw.text((x,y),s,font=font,fill='#1c3937')
    label(28,17,'What changes when we remove surface detail?',28,True)
    label(28,66,'First seed   /   1024 × 1024 outputs   /   Same objects, bounding boxes and camera',19)
    for j,s in enumerate(['Original','Original · flat','Fitted · flat','Fitted · transfer','Fitted · wood']):
        label(28+252*j,107,s,19,True)
    indices=[0,16,32,48,64]
    for j,i in enumerate(indices):
        p=prompts[i]
        y=144+276*j
        label(28,y,p['text'],16)
        for k,m in enumerate(methods):
            root=Path('materials' if m in ['flat','block','transfer'] else '.')
            with Image.open(root/'out'/m/f'{i:02d}-0.png') as im:
                page.paste(im.convert('RGB').resize((240,240),Image.Resampling.LANCZOS),(28+252*k,y+25))
    label(28,1535,'COCO image adaptations · CC BY-SA 4.0 · See source records',15)
    page.save('materials.jpg',quality=88)
if __name__=='__main__':main()
