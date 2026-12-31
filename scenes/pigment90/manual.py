"""Human-readable check of BOTH requested colors and recognizable categories. First seed only."""
from pathlib import Path
import random,json,sys,zipfile
from collections import Counter
from plan import sha,read,save
methods=['infill','pigment','fixed','reference']
def cases():
    rng=random.Random(9003932)
    for i in range(0,72,3):
        names=methods.copy();rng.shuffle(names)
        yield 'confirm',i,names
def render():
    from PIL import Image,ImageDraw,ImageFont
    import textwrap
    font=ImageFont.truetype('DejaVuSans-Bold.ttf',14)
    with zipfile.ZipFile('color_review.zip','w') as z:
        for i,(g,j,order) in enumerate(cases()):
            if i%8==0:
                out=Image.new('RGB',(860,2000),'#f6f4ed')
                draw=ImageDraw.Draw(out)
                h=read(g+'_hashes')
                ps=read('holdout' if g=='fresh' else g)
            y=i%8*246
            title=str(i)+'   '+ps[j]['text']
            draw.multiline_text((12,y+1),'\n'.join(textwrap.wrap(title,74)[:3]),font=font,spacing=1,fill='#143534')
            k=f'{j:02d}-0'
            for col,m in enumerate(order):
                f=Path(g,m,k+'.png')
                assert sha(f.read_bytes())==h[m][k][0]
                with Image.open(f) as im:out.paste(im.resize((192,192),Image.Resampling.LANCZOS),(10+col*207,y+51))
            if i%8==7:
                f='review'+str(i//8)+'.jpg'
                draw.text((12,1971),'First seed · Photo and annotation credits in the corresponding gallery',font=font,fill='#143534')
                out.save(f,quality=82)
                z.writestr(zipfile.ZipInfo(f),Path(f).read_bytes())
def report():
    ratings=Path('color_grades.txt').read_text().split()
    assert len(ratings)==24
    scores={m:Counter() for m in methods}
    rows=[]
    for i,(g,j,order) in enumerate(cases()):
        assert len(ratings[i])==4 and set(ratings[i])<=set('YN')
        grades=dict(zip(order,ratings[i]))
        for m,r in grades.items():scores[m][r]+=1
        rows.append(dict(group=g,key=f'{j:02d}-0',ratings=grades))
    print(scores)
    save('manual',dict(scores=scores,rows=rows))
if __name__=='__main__':
    if '--report' in sys.argv:report()
    else:render()
