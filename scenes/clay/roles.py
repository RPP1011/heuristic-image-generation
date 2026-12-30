"""First occurrence of each single-role prompt, same seed across methods."""
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from build import packed
from prompts import manifest,ROLES
import io
def sheet():
    prompts=manifest()
    image=Image.new('RGB',(1320,1900),'#faf8f3')
    draw=ImageDraw.Draw(image)
    def label(x,y,s,size,bold=False):
        font=ImageFont.truetype('DejaVuSans'+('-Bold' if bold else '')+'.ttf',size)
        draw.text((x,y),s,font=font,fill='#203c39')
    label(24,14,'Surface geometry    /    First example of each role',30,True)
    label(24,59,'First seed per prompt at 1024 × 1024. Columns use the same prompt and seed.',18)
    for j,name in enumerate(['Previous','Hollow','Part detail','Sculpted','SANA-Sprint']):
        label(24+257*j,99,name,20,True)
    with packed('previews') as a:
        for i,role in enumerate(ROLES):
            p=next(p for p in prompts if p.get('roles')==[role])
            raw=a.extractfile(f"{p['index']:02d}-0.webp").read()
            row=Image.open(io.BytesIO(raw))
            y=143+286*i
            label(24,y,p['text'],17,True)
            for j,k in enumerate([0,1,2,4,5]):
                tile=row.crop((k*256,0,(k+1)*256,256))
                image.paste(tile.resize((246,246),Image.Resampling.LANCZOS),(24+257*j,y+29))
    label(24,1864,'Google Quick, Draw! adaptations · CC BY 4.0     /     Reduced previews from the archived outputs',15)
    image.save('roles.jpg',quality=90)
if __name__=='__main__':sheet()
