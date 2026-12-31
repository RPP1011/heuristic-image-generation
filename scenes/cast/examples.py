"""Controlled edits use the same prompt and seed throughout each row."""
from render import *
import io,zipfile
from PIL import Image,ImageFont,ImageDraw
def main():
    prompts=['A dog is sitting down in a backseat.','A brown cat lying on a black suitcase.',
             'A giraffe is standing by some brush in a field.','A flying airplane being viewed through power lines.']
    sheet=Image.new('RGB',(1430,1110),'#f8f6ef')
    d=ImageDraw.Draw(sheet)
    def label(x,y,t,s=17):
        d.text((x,y),t,font=ImageFont.truetype('DejaVuSans-Bold.ttf',s),fill='#173b37')
    for i in range(6):label(17+i*234,13,f'View {1+i//3} · source {i%3+1}')
    with browser() as page,zipfile.ZipFile('example.zip','w') as z:
        def write(k,b):
            z.writestr(zipfile.ZipInfo(k,(2020,1,1,0,0,0)),b,compress_type=zipfile.ZIP_DEFLATED)
        for i,t in enumerate(prompts):
            y=55+i*255
            label(17,y,t)
            png,r,_=draw(page,t,874,'cast')
            if i==0:
                write('dog.png',png)
                write('dog.json',json.dumps(r,indent=1))
            assert r['plan']['cast']['layers'],t
            for j in range(6):
                page.select_option('#fixedSource',str(j))
                b=base64.b64decode(page.evaluate("image.toDataURL().split(',')[1]"))
                im=Image.open(io.BytesIO(b)).convert('RGB')
                sheet.paste(im.resize((220,220),Image.Resampling.LANCZOS),(17+j*234,y+26))
        for k in ['fusion','habitat']:write(k+'-sources.json',Path('../'+k+'/sources.json').read_bytes())
    label(17,1074,'Seed 874 · The override applies to all fitted subjects · COCO and Quick, Draw! CC BY 4.0 · Photos CC BY 2.0 · Credits in example.zip',15)
    sheet.save('choices.jpg',quality=87)
if __name__=='__main__':main()
