"""Hold the plans and source appearances fixed while reversing the binding in the UI."""
from render import *
from PIL import Image,ImageDraw,ImageFont
import io,zipfile

def examples():
    rows=read('pairs.json')
    hashes=read('paired_hashes.json')
    examples=[0,4,10,24,36]
    pic=Image.new('RGB',(1190,1720),'#f6f4ed')
    d=ImageDraw.Draw(pic)
    def label(x,y,t,n=18):
        d.text((x,y),t,font=ImageFont.truetype('DejaVuSans-Bold.ttf',n),fill='#163e3c')
    for i,t in enumerate(['Prompt','Contact guides','Reverse roles','Reversed prompt']):
        label(20+290*i,14,t,21)
    with browser() as page,zipfile.ZipFile('edits.zip','w') as z:
        def save(k,b):
            z.writestr(zipfile.ZipInfo(k,(2020,1,1,0,0,0)),b,compress_type=zipfile.ZIP_DEFLATED)
        for row,i in enumerate(examples):
            p=rows[i]
            y=57+row*324
            label(20,y,p['text']+'    /    '+rows[i+1]['text'])
            png,r,_=draw(page,p['text'],p['seeds'][0],'perch')
            key=f'{i:02d}-0'
            assert sha(png)==hashes['perch'][key][0]
            page.check('#guides')
            guide=base64.b64decode(page.evaluate("image.toDataURL().split(',')[1]"))
            page.uncheck('#guides')
            page.click('#swap')
            rev=page.evaluate('record')
            assert rev['plan']['objects']==r['plan']['objects']
            assert rev['plan']['background']==r['plan']['background']
            edit=base64.b64decode(page.evaluate("image.toDataURL().split(',')[1]"))
            inv=Path('paired','perch',f'{i+1:02d}-0.png').read_bytes()
            assert sha(inv)==hashes['perch'][f'{i+1:02d}-0'][0]
            for col,b in enumerate([png,guide,edit,inv]):
                im=Image.open(io.BytesIO(b)).convert('RGB')
                assert im.size==(1024,1024)
                pic.paste(im.resize((280,280),Image.Resampling.LANCZOS),(20+290*col,y+30))
            for name,b,rec in [('original',png,r),('reversed',edit,rev)]:
                save(key+'-'+name+'.png',b)
                save(key+'-'+name+'.json',json.dumps(rec,indent=1)+'\n')
        for f in ['fusion','habitat']:save(f+'-sources.json',Path('../'+f+'/sources.json').read_bytes())
    label(20,1684,'Same sources in columns 1–3 · Column 4 resamples from the reversed sentence · See edits.zip for credits',16)
    pic.save('edits.jpg',quality=86)
    # Distribute one archive per example so each has its own sources and programs.
    with zipfile.ZipFile('edits.zip') as z:
        for i in examples:
            with zipfile.ZipFile(f'edits-{i:02d}.zip','w') as out:
                for f in z.namelist():
                    if f.startswith(f'{i:02d}-') or f.endswith('sources.json'):
                        out.writestr(zipfile.ZipInfo(f,(2020,1,1,0,0,0)),z.read(f),compress_type=zipfile.ZIP_DEFLATED)
if __name__=='__main__':examples()
