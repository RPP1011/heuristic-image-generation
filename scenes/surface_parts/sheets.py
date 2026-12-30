"""Create 320 px study previews and a labeled plate of fixed indices."""
from pathlib import Path
import json
from PIL import Image, ImageFont, ImageDraw

METHODS=['vector','coarse','predict','coded','reference']
FIXED=[0,4,14,20]


def text(draw,x,y,label,size,bold=False):
    font=ImageFont.truetype('DejaVuSans'+('-Bold' if bold else '')+'.ttf',size)
    draw.text((x,y),label,fill='#193e39',font=font)


def main():
    prompts=json.loads(Path('prompts.json').read_text())
    traces=json.loads(Path('caption_draws.json').read_text())
    folder=Path('sheets')
    folder.mkdir(exist_ok=True)
    plate=Image.new('RGB',(1132,1362),'#f8f6f0')
    draw=ImageDraw.Draw(plate)
    text(draw,26,17,'How much detail survives?',34,True)
    text(draw,27,61,'1024 × 1024 outputs shown at 262 px   /   Same prompt and seed across each row',20)
    for x,label in enumerate(['Vector','Predicted detail','Source codes','SANA-Sprint']):
        text(draw,26+272*x,101,label,20,True)
    for row in traces:
        key=row['key']
        i=int(key[:2])
        strip=Image.new('RGB',(5*320,320),'#ebe9e1')
        on_plate=i in FIXED and key.endswith('0')
        if on_plate:
            top=140+297*FIXED.index(i)
            text(draw,26,top,prompts[i]['text'],18)
        for j,mode in enumerate(METHODS):
            if 'error' in row and mode!='reference':
                cell=Image.new('RGB',(320,320),'#ebe9e1')
                text(ImageDraw.Draw(cell),59,148,'Unsupported prompt',19)
            else:
                with Image.open(f'out/{mode}/{key}.png') as im:
                    assert im.size==(1024,1024)
                    cell=im.convert('RGB').resize((320,320),Image.Resampling.LANCZOS)
            strip.paste(cell,(320*j,0))
            if on_plate and mode!='coarse':
                plate.paste(cell.resize((262,262),Image.Resampling.LANCZOS),(26+272*(j-(j>0)),top+22))
        strip.save(folder/(key+'.webp'),quality=85)
    text(draw,26,1331,'COCO adaptations · CC BY-SA 4.0 · Prompt IDs 0, 4, 14 and 20 · Credits in the offline comparison',15)
    plate.save('surface_comparison.jpg',quality=95)


if __name__=='__main__':
    main()
