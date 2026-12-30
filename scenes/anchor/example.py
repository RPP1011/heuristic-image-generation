"""Selected examples. Verify every source against its full-resolution digest."""
import json,hashlib
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from build import packed

def read(file):return json.loads(Path(file+'.json').read_text())
def main():
    with packed('archive') as a:
        hashes={k:h for h,k in (line.decode().split() for line in a.extractfile('hashes.txt'))}
        records=json.load(a.extractfile('scores.json'))
    records+=read('texture')+read('literal')
    hashes.update({'aligned/'+k+'.png':h for k,h in read('aligned').items()})
    hashes.update({'literal/'+k+'.png':r['sha'] for k,r in read('subjects').items()})
    prompts=read('prompts')
    w=360;page=Image.new('RGB',(1532,1515),'#f6f4ed')
    d=ImageDraw.Draw(page)
    def label(x,y,text,size,bold=False,ink='#143941'):
        d.text((x,y),text,fill=ink,font=ImageFont.truetype('DejaVuSans'+('-Bold' if bold else '')+'.ttf',size))
    for col,name in enumerate(['Gather','Anchor + texture','+ Prefer named objects','SANA-Sprint']):
        label(28+col*372,20,name,23,True)
    for row,i in enumerate([40,63,48]):
        y=77+row*464
        label(28,y,prompts[i]['text'],22,True)
        key=f"{i:02d}-0"
        for col,m in enumerate(['gather','aligned','literal','reference']):
            r=next(r for r in records if r['method']==m and r['key']==key)
            k=m+'/'+key+'.png'
            path=Path('out')/k
            assert hashlib.sha256(path.read_bytes()).hexdigest()==hashes[k]
            with Image.open(path) as im:
                page.paste(im.convert('RGB').resize((w,w),Image.Resampling.LANCZOS),(28+372*col,y+40))
            label(28+372*col,y+409,'Caption rank '+str(r['rank'])+' of 96',18,ink='#395964')
    label(28,1469,'First seed · Selected examples · COCO and Quick, Draw! CC BY 4.0 · Photo adaptations CC BY 2.0 · Credits in viewer',17)
    page.save('examples.jpg',quality=85)
if __name__=='__main__':main()
