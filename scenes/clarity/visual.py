"""Diagnostic comparisons from verified browser outputs. No renders are retouched."""
from PIL import Image,ImageDraw,ImageFont
import json,hashlib
from pathlib import Path
def read(f):return json.loads(Path(f+'.json').read_text())

def sheet(name,columns,rows):
    y0=76
    w=300
    dx=w+16
    dy=w+102
    width=dx*len(columns)+44
    page=Image.new('RGB',(width,len(rows)*dy+124),'#f6f4ec')
    draw=ImageDraw.Draw(page)
    def label(x,y,s,n,bold=False):
        font=ImageFont.truetype('DejaVuSans'+('-Bold' if bold else '')+'.ttf',n)
        draw.text((x,y),s,font=font,fill='#143c3b')
    for j,text in enumerate(columns):label(30+j*dx,21,text,22,True)
    for i,(title,items) in enumerate(rows):
        y=y0+i*dy
        label(30,y,title,20,True)
        for j,(key,digest,caption) in enumerate(items):
            path=Path('out')/(key+'.png')
            assert hashlib.sha256(path.read_bytes()).hexdigest()==digest
            with Image.open(path) as im:
                page.paste(im.convert('RGB').resize((w,w),Image.Resampling.LANCZOS),(30+j*dx,y+38))
            label(30+j*dx,y+350,caption,16)
    label(30,page.height-38,'Selected first seeds · Detector scores · Photos adapted under CC BY 2.0 · COCO and Quick, Draw! CC BY 4.0 · Credits in studio',15)
    page.save(name+'.jpg',quality=84,optimize=True)

def main():
    prompts=read('../anchor/prompts')
    hashes={**read('hashes'),**read('more_hashes')}
    presence={**read('presence'),**read('more_presence')}
    layers=read('layers')
    isolated=read('isolated')
    rows=[]
    for i in [48,52,81,86]:
        k=f'{i:02d}-0'
        items=[]
        for m in ['anchor','self','chroma','luma','clarity']:
            code=m+'/'+k
            label='   '.join('%s %.2f'%(tag,p) for tag,p in presence[code].items())
            items.append((code,hashes[m][k][0],label))
        rows.append((prompts[i]['text'],items))
    sheet('examples',['Anchor','Own palette','Borrow chroma','Borrow brightness','Both + warp'],rows)
    rows=[]
    for k in ['48-0-17','50-0-1','63-0-6','76-0-59']:
        row=layers['anchor'][k]
        name=row['name']
        key='anchor/'+k[:4]
        items=[(key,hashes['anchor'][k[:4]][0],name+' %.2f'%presence[key][name])]
        for v in ['solo','plain','center','large']:
            code='anchor/'+k+'-'+v
            items.append((code,row[v],name+' %.2f'%isolated[code][name]))
        rows.append((prompts[int(k[:2])]['text'],items))
    sheet('isolation',['Anchor','Remove others','Gray background','Center largest','Fit to 640 px'],rows)
if __name__=='__main__':main()
