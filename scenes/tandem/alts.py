"""Save all exploratory variant previews next to their fixed counterparts."""
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import zipfile,io,hashlib
from report import read
def main():
    with zipfile.ZipFile('alternative.zip','w') as z:
        def add(path,b):
            z.writestr(zipfile.ZipInfo(path,date_time=(2020,1,1,0,0,0)),b,compress_type=zipfile.ZIP_DEFLATED,compresslevel=7)
        total=0
        for g in ('focus','natural'):
            prompts=read(g)
            H={**read(g+'_hashes'),**read('extra/'+g+'_hashes')}
            for start in range(0,len(prompts),6):
                sheet=Image.new('RGB',(1060,1800),'#f6f4ed')
                def label(x,y,t,n=16):
                    ImageDraw.Draw(sheet).text((x,y),t,fill='#163e3c',font=ImageFont.truetype('DejaVuSans-Bold.ttf',n))
                for col,title in enumerate(['Tandem A','Prototype A','Tandem B','Prototype B']):label(15+260*col,12,title,22)
                for p in prompts[start:start+6]:
                    y=52+(p['index']-start)*284
                    label(15,y,p['text'] if len(p['text'])<95 else p['text'][:92]+'…')
                    for j in (0,1):
                        k=f"{p['index']:02d}-{j}"
                        for c,m in enumerate(['tandem','prototype']):
                            path=Path('extra' if c else '.',g,m,k+'.png')
                            assert hashlib.sha256(path.read_bytes()).hexdigest()==H[m][k][0]
                            with Image.open(path) as im:pic=im.convert('RGB').resize((240,240),Image.Resampling.LANCZOS)
                            sheet.paste(pic,(15+260*(2*j+c),y+30))
                            total+=1
                label(15,1758,'COCO and Quick, Draw! CC BY 4.0 · Adapted photos BY and BY-SA 2.0 · Source lists included',15)
                buf=io.BytesIO()
                sheet.save(buf,'JPEG',quality=78)
                add(f'{g}-{start:02d}.jpg',buf.getvalue())
        assert total==576
        for spec in ['fusion/sources','actors/actor_credits','habitat/sources']:
            add(spec.replace('/','-')+'.json',Path('../'+spec+'.json').read_bytes())
        for g in ['focus','natural']:
            add(g+'.json',Path(g+'.json').read_bytes())
            add(g+'_trace.json',Path('extra',g+'_trace.json').read_bytes())
    print("SUCCESS")
if __name__=='__main__':main()
