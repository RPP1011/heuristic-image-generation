"""Every ninth eligible seed A target in prompt and class order, with detector scores."""
from PIL import Image,ImageDraw,ImageFont
from pathlib import Path
from plan import read,sha
import io
def main():
    methods=['vista','intact','voted','contour','accent']
    records=read('isolated')
    scores=read('recognition')
    boxes=read('natural_boxes')
    hashes=read('natural_hashes')
    keys=[k for k in sorted(records['vista']) if k[3]=='0'][::9]
    out=Image.new('RGB',(1400,152+244*len(keys)),'#f6f4ed')
    pen=ImageDraw.Draw(out)
    def label(x,y,s,n=19):
        pen.text((x,y),s,font=ImageFont.truetype('DejaVuSans-Bold.ttf',n),fill='#173636')
    def put(x,y,f,d):
        data=Path(f).read_bytes()
        assert sha(data)==d
        with Image.open(io.BytesIO(data)) as im:out.paste(im.resize((210,210),Image.Resampling.LANCZOS),(x,y))
    label(18,12,'Individual layers at scene scale',32)
    label(18,58,'Target confidence from Faster R-CNN · Seed A · Same center, size limit and color terms',18)
    for i,m in enumerate(methods+['contour scene']):label(18+230*i,96,m.title())
    for j,k in enumerate(keys):
        t,name=k.split('/')
        y=128+244*j
        for i,m in enumerate(methods):
            h=records[m][k]['sha']
            put(18+i*230,y,'isolated/'+h+'.png',h)
            label(18+i*230,y+212,(t[:2]+' '+name+'  ' if i==0 else '')+format(scores[h].get(name,0.),'.2f'),15)
        put(1168,y,'natural/contour/'+t+'.png',hashes['contour'][t][0])
        label(1168,y+212,format(boxes['contour/'+t][name][0],'.2f'),15)
    label(18,128+244*len(keys),'COCO and LVIS annotations CC BY 4.0 · Artwork CC BY-SA 2.0 · Sources in natural.zip',13)
    out.save('isolation.jpg',quality=90)
if __name__=='__main__':main()
