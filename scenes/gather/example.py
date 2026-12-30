"""Display two contrasting retrieval outcomes. Read only hash-verified renders."""
import json,hashlib
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from build import packed

def main():
    with packed('archive') as a:
        hashes={k:h for h,k in (line.decode().split() for line in a.extractfile('hashes.txt'))}
        main=json.load(a.extractfile('scores.json'))
    broad=json.loads(Path('broad.json').read_text())
    prompts=json.loads(Path('broad/prompts.json').read_text())
    target=next(r for r in prompts if r['row']==1100)
    first=json.loads(Path('prompts.json').read_text())[0]
    w=440;page=Image.new('RGB',(1400,1195),'#f6f4ed')
    d=ImageDraw.Draw(page)
    def label(x,y,text,size,bold=False,ink='#143941'):
        d.text((x,y),text,fill=ink,font=ImageFont.truetype('DejaVuSans'+('-Bold' if bold else '')+'.ttf',size))
    for col,name in enumerate(['Habitat','Gather','SANA-Sprint']):
        label(30+col*450,20,name,26,True)
    for row,(p,records,folder,n) in enumerate([(target,broad,Path('broad'),48),(first,main,Path('.'),96)]):
        y=82+row*538
        label(30,y,p['text'],22,True)
        key=f"{p['index']:02d}-0"
        for col,m in enumerate(['habitat','gather','reference']):
            r=next(r for r in records if r['method']==m and r['key']==key)
            k=m+'/'+key+'.png'
            path=folder/'out'/k
            assert hashlib.sha256(path.read_bytes()).hexdigest()==(hashes[k] if row else r['sha'])
            with Image.open(path) as im:
                page.paste(im.convert('RGB').resize((w,w),Image.Resampling.LANCZOS),(30+450*col,y+40))
            label(30+450*col,y+487,'Caption rank '+str(r['rank'])+' of '+str(n),19,ink='#395964')
    label(30,1150,'First seed · Selected examples · COCO and Quick, Draw! CC BY 4.0 · Photo adaptations CC BY 2.0 · Credits in viewer',17)
    page.save('examples.jpg',quality=83)
if __name__=='__main__':main()
