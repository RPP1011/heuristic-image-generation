from render import *
from PIL import Image,ImageDraw,ImageFont
import io,zipfile
def main():
    prompts=['A man riding a bicycle on the street.','A woman sitting on a bench in a park.',
             'A person holding a suitcase in an airport.','A woman riding a horse in a field.']
    sheet=Image.new('RGB',(1120,1370),'#f6f4ed')
    d=ImageDraw.Draw(sheet)
    def label(x,y,t,n=18):d.text((x,y),t,font=ImageFont.truetype('DejaVuSans-Bold.ttf',n),fill='#163e3c')
    for i,title in enumerate(['Tailor','Apart','Halfway','Tandem']):label(20+270*i,14,title,22)
    with browser() as page,zipfile.ZipFile('example.zip','w') as archive:
        def add(name,b):
            archive.writestr(zipfile.ZipInfo(name,date_time=(2020,1,1,0,0,0)),b,compress_type=zipfile.ZIP_DEFLATED)
        for i,text in enumerate(prompts):
            y=58+313*i
            label(20,y,text)
            for j,mode in enumerate(['tailor','apart','tandem','tandem']):
                png,record,_=draw(page,text,874,mode)
                if j==2:
                    data=page.evaluate("""()=>{$('join').value=.5;paint();return image.toDataURL().split(',')[1]}""")
                    png=base64.b64decode(data)
                tile=Image.open(io.BytesIO(png)).convert('RGB').resize((256,256),Image.Resampling.LANCZOS)
                sheet.paste(tile,(20+270*j,y+34))
            if not i:
                add('bicycle.png',png)
                add('bicycle.json',json.dumps(record,indent=2))
        for name in ['fusion/sources','habitat/sources','actors/actor_credits']:add(name.replace('/','-')+'.json',Path('../'+name+'.json').read_bytes())
    label(20,1320,'Seed 874 · Training offsets at 0%, 50% and 100% · COCO and Quick, Draw! CC BY 4.0 · Photos BY and BY-SA 2.0',15)
    sheet.save('examples.jpg',quality=87)
if __name__=='__main__':main()
