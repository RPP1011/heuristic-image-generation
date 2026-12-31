"""Fixed indices for the whole-object comparison, with exact PNG verification."""
from plan import read,save,sha
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import io
def main():
    sheet=Image.new('RGB',(1340,2400),'#f6f4ed')
    def caption(x,y,t,n):ImageDraw.Draw(sheet).text((x,y),t,font=ImageFont.truetype('DejaVuSans-Bold.ttf',n),fill='#173636')
    methods=['intact','scrambled','all','learned_all','whole']
    for j,t in enumerate(['Intact','Scrambled','Geometry','Learned','One pass']):caption(15+264*j,12,t,22)
    credits=set()
    for r,(g,i) in enumerate([('focus',i) for i in range(0,96,24)]+[('fresh',i) for i in range(0,96,24)]):
        k=f'{i:02d}-0'
        text=read('holdout' if g=='fresh' else g)[i]['text']
        top=54+r*288
        caption(15,top,text[:130],15)
        for layer in read(g+'_whole')[k]['layers']:credits.update(layer['images'])
        for j,m in enumerate(methods):
            h=read(('comparison/' if m=='whole' else '')+g+'_hashes')
            data=Path(g,m,k+'.png').read_bytes()
            assert sha(data)==h[m][k][0]
            with Image.open(io.BytesIO(data)) as im:sheet.paste(im.resize((252,252),Image.Resampling.LANCZOS),(15+264*j,top+25))
    caption(15,2360,'Seed A · COCO and LVIS CC BY 4.0 · Adapted photography CC BY-SA 2.0 · See credits.json',14)
    sheet.save('comparison.jpg',quality=88)
    save('credits',[v for v in read('sources')+read('extra_sources') if v['image'] in credits])
    print('SHEET')
if __name__=='__main__':main()