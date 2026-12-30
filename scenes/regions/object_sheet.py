"""Fixed first-view comparisons across representative classes in the object bank."""
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import base64,io,gzip,json
import numpy as np
from containment import maps
from build import packed
def main():
    db=json.loads(gzip.decompress(b''.join(p.read_bytes() for p in sorted(Path('checkpoint').glob('*.chunk')))))
    with packed('../structure/checkpoint') as f:atlas=json.load(f.extractfile('atlas_parts.json'))
    with packed('../views/checkpoint') as f:catalog=json.load(f.extractfile('views.json'))['catalog']
    page=Image.new('RGB',(1468,1590),'#f8f6f1')
    draw=ImageDraw.Draw(page)
    def label(x,y,s,n=17,bold=False):
        font=ImageFont.truetype('DejaVuSans'+('-Bold' if bold else '')+'.ttf',n)
        draw.text((x,y),s,font=font,fill='#173331')
    label(24,18,'What do the learned regions preserve?',30,True)
    label(24,63,'First view per category  /  fixed pose  /  the colored map shows the partition before framing',18)
    for i,s in enumerate(['Map','Grid','Regions','Learned detail','Remix','Source']):
        label(27+238*i,106,s,18,True)
    for j,name in enumerate(['dog','bicycle','clock','cat','zebra','airplane']):
        src=atlas[name][0]['id'] if name in atlas else catalog[name]['contrast'][0]['key']
        item=db['items'][src]
        _,ids=maps(item)
        colors=np.uint8(50+((ids[:,:,None]*[73,139,179])%185))
        colors[ids==0]=[249,249,247]
        y=142+j*235
        page.paste(Image.fromarray(colors).resize((196,196),Image.Resampling.NEAREST),(37,y+5))
        label(28,y+203,name+' · '+str(item['count'])+' regions',15)
        for i,mode in enumerate(['grid','regions','detail','remix','source']):
            with Image.open('objects/'+mode+'/'+src+'.png') as pic:
                page.paste(pic.convert('RGB').resize((226,226),Image.Resampling.LANCZOS),(262+238*i,y))
    label(24,1558,'COCO photo adaptations · CC BY-SA 4.0 · Source IDs and original credits in the studio',15)
    page.save('objects.jpg',quality=90)

if __name__=='__main__':main()
