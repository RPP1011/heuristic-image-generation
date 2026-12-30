"""One preview strip for every draw, with failures retained."""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import json

METHODS=['legacy','flat','learned','rules','plan','reference']
INDICES=[0,12,16,24,32]


def label(img,x,y,text,size,bold=False):
    font=ImageFont.truetype('DejaVuSans'+('-Bold' if bold else '')+'.ttf',size)
    ImageDraw.Draw(img).text((x,y),text,font=font,fill='#173d39')


def main():
    prompts=json.loads(Path('prompts.json').read_text())
    folder=Path('sheets')
    folder.mkdir(exist_ok=True)
    page=Image.new('RGB',(1046,1594),'#f8f6ef')
    label(page,26,17,'Does the relation survive rendering?',34,True)
    label(page,26,62,'Same 1024 px output size and seed in each row   /   First seed shown',20)
    for j,m in enumerate(['Flat layout','Rules','Learned + rules','SANA-Sprint']):
        label(page,25+j*250,105,m,20,True)
    for i,p in enumerate(prompts):
        for j in [0,1]:
            name=f'{i:02d}-{j}'
            strip=Image.new('RGB',(6*256,256))
            for k,m in enumerate(METHODS):
                f=Path('out')/m/(name+'.png')
                if f.exists():
                    with Image.open(f) as image:
                        assert image.size==(1024,1024)
                        im=image.convert('RGB').resize((256,256),Image.Resampling.LANCZOS)
                else:
                    assert m!='reference'
                    im=Image.new('RGB',(256,256),'#eeeae1')
                    label(im,53,115,'No supported subject',14)
                strip.paste(im,(k*256,0))
                if i in INDICES and j==0 and k in (1,3,4,5):
                    top=141+282*INDICES.index(i)
                    if k==1:label(page,26,top,p['text'],18)
                    pos=(1,3,4,5).index(k)
                    page.paste(im.resize((241,241),Image.Resampling.LANCZOS),(26+250*pos,top+26))
            strip.save(str(folder/(name+'.webp')),quality=83)
    label(page,26,1558,'Prompts 0, 12, 16, 24, 32   /   COCO adaptations · CC BY-SA 4.0 · Credits in the offline comparison',15)
    page.save('relation_examples.jpg',quality=94)


if __name__=='__main__':
    main()
