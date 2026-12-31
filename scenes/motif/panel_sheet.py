"""Show fixed equally spaced cases. The source crop is an evaluation control."""
from report import read
from PIL import Image,ImageDraw,ImageFont
from pathlib import Path
def main():
    rows=read('nouns')['rows']
    out=Image.new('RGB',(1080,2310),'#f6f4ed')
    def text(x,y,s,n=15):
        ImageDraw.Draw(out).text((x,y),s,font=ImageFont.truetype('DejaVuSans-Bold.ttf',n),fill='#173636')
    for j,name in enumerate(['Source','Motif','Ink','Press','Rigid']):text(15+j*212,13,name,20)
    for i,r in enumerate(rows[::27][:10]):
        y=57+i*221
        text(15,y,f"{r['label']} · COCO training image {r['source']} · confirmation {r['key']}, layer {r['layer']}")
        for j,m in enumerate(['photo','motif','ink','press','rigid']):
            with Image.open(Path('panels',f"{r['key']}_{r['layer']}_{m}.png")) as im:
                out.paste(im.resize((186,186),Image.Resampling.LANCZOS),(15+j*212,y+24))
    text(15,2270,'COCO CC BY 4.0 · Photos BY / BY-SA 2.0 · Attribution by image ID in sources.json',14)
    out.save('panels.jpg',quality=88)
if __name__=='__main__':main()
