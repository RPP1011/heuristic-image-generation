"""Score each pair as both, left, right or neither prompt satisfied (B/L/R/N)."""
from plan import read,save,sha
from pathlib import Path
from collections import Counter
import random,zipfile,sys
METHODS=['consensus','ground','reference']

def cases():
    rng=random.Random(8320407)
    ids=list(range(8))+rng.sample(range(16,32),8)
    for i in ids:
        order=METHODS.copy()
        rng.shuffle(order)
        yield i,[(m,0) for m in order]

def render():
    from PIL import Image,ImageDraw,ImageFont
    ps=read('focus');h=read('focus_hashes')
    def tile(m,i,j,d):
        k=f'{i:02d}-{j}';p=Path('focus',m,k+'.png')
        assert sha(p.read_bytes())==h[m][k][0]
        with Image.open(p) as im:return im.resize((d,d),Image.Resampling.LANCZOS)
    def label(out,x,y,t,size):
        ImageDraw.Draw(out).text((x,y),t,fill='#123838',font=ImageFont.truetype('DejaVuSans-Bold.ttf',size))
    with zipfile.ZipFile('review.zip','w') as z:
        for row,(i,cols) in enumerate(cases()):
            if row%8==0:sheet=Image.new('RGB',(1008,1590),'#f5f2e9')
            y=(row%8)*197
            label(sheet,9,y+3,str(row)+'   '+ps[2*i]['text']+'   /   '+ps[2*i+1]['text'],14)
            for col,(m,flip) in enumerate(cols):
                for j in [0,1]:sheet.paste(tile(m,2*i+(j^flip),1,154),(10+col*336+j*156,y+31))
            if row%8==7:
                label(sheet,10,1565,'B both correct     L only left correct     R only right correct     N neither correct     ·     All pairs use seed B',13)
                f='panel'+str(row//8)+'.jpg'
                sheet.save(f,quality=88);z.writestr(zipfile.ZipInfo(f),Path(f).read_bytes())
    sheet=Image.new('RGB',(1290,1622),'#f5f2e9')
    for col,title in enumerate(['Consensus','Ground','SANA-Sprint']):label(sheet,12+430*col,10,title,21)
    for row,i in enumerate([0,4,8,12,16,20,24,28]):
        y=47+row*194
        label(sheet,12,y,ps[2*i]['text']+'    /    '+ps[2*i+1]['text'],14)
        for col,m in enumerate(METHODS):
            for j in [0,1]:sheet.paste(tile(m,2*i+j,0,163),(47+430*col+j*169,y+23))
    label(sheet,12,1601,'First seed. Read the two captions from left to right. Credits in the focus gallery.',12)
    sheet.save('switch.jpg',quality=89)

def report():
    a=Path('ratings.txt').read_text().split()
    assert len(a)==16
    scores={m:Counter() for m in METHODS};rows=[]
    for k,(i,cols) in enumerate(cases()):
        assert len(a[k])==3 and set(a[k])<=set('BLRN')
        for v,(m,flip) in zip(a[k],cols):
            scores[m][v]+=1
            rows.append(dict(group=i,method=m,selection=v))
    save('review',dict(rows=rows,scores=scores));print(scores)
if __name__=='__main__':
    if '--report' in sys.argv:report()
    else:render()
