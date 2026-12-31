"""Diagnostic cases inspired by the preceding experiment. Excluded from the benchmark."""
from plan import save
from vista import Vista
from PIL import Image,ImageDraw,ImageFont
from draw import embed
rows=['A mountain','A city','A beach','A forest','A field','A lake']
methods=['gesture','fusion','vista']
out=Image.new('RGB',(1048,2288),'#faf6ec')
def title(x,y,t,size):
    ImageDraw.Draw(out).text((x,y),t,font=ImageFont.truetype('DejaVuSans-Bold.ttf',size),fill='#183533')
data={}
for x,m in enumerate(methods):
    e=Vista(m)
    title(16+344*x,12,m.title(),23)
    for y,t in enumerate(rows):
        p=e.plan(t,27);field=p.get('field',{})
        data[m+'/'+t]=dict(credits=embed(e,p)["credits"],foreground=[l['kind'] for l in p['layers']],field={k:v for k,v in field.items() if k!='grid'})
        if x==0:title(16,53+y*372,t,19)
        im=Image.fromarray(e.render(p)[:,:,::-1])
        out.paste(im.resize((328,328),Image.Resampling.LANCZOS),(16+344*x,83+372*y))
out.save('demo.jpg',quality=90)
save('demo',data)
