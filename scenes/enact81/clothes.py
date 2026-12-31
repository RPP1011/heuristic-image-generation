"""Show all affected scenario pairs from the first seed of the controlled test."""
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from plan import read,sha
edits=read('attachment/focus_edits')
keys=sorted(k for k in edits if k[-1]=='0' and int(k[:2])%2==0)
width=1000;height=76+((len(keys)+1)//2)*258
sheet=Image.new('RGB',(width,height),'#f5f2e9')
def label(x,y,t,n=13):ImageDraw.Draw(sheet).text((x,y),t,font=ImageFont.truetype('DejaVuSans-Bold.ttf',n),fill='#123838')
for col in (0,500):
    label(col+13,10,'Enact',20);label(col+254,10,'Worn clothing',20)
for i,k in enumerate(keys):
    x=(i%2)*500+13;y=49+(i//2)*258
    label(x,y,read('focus')[int(k[:2])]['text'][:68],11)
    for j,m in enumerate(['enact','bound']):
        f=Path('attachment' if j else '.', 'focus',m,k+'.png')
        h=read('attachment/focus_hashes' if j else 'focus_hashes')
        assert sha(f.read_bytes())==h[m][k][0]
        with Image.open(f) as im:sheet.paste(im.resize((230,230),Image.Resampling.LANCZOS),(x+j*241,y+20))
label(13,height-25,'Post hoc clothing experiment. First caption and seed in every affected controlled scenario. Photo credits in the focus gallery.',12)
sheet.save('clothes.jpg',quality=87)
