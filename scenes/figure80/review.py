"""Second-seed review, eight randomly chosen prompts per stratum, shuffled by row."""
from pathlib import Path
import random,json,sys,zipfile
from collections import Counter
from plan import sha,read,save
methods=['context','rig','blend','atelier','reference']
def cases():
    rng=random.Random(803421)
    for g,start in [('fresh',0),('fresh',48),('natural',0)]:
        rows=read(g+'_context')
        pool=[i for i in range(start,start+48) if any('figure' in l for l in rows[f'{i:02d}-1']['layers'])]
        for i in rng.sample(pool,8):
            names=methods.copy();rng.shuffle(names)
            yield g,i,names
def render():
    from PIL import Image,ImageDraw,ImageFont
    import textwrap
    font=ImageFont.truetype('DejaVuSans-Bold.ttf',14)
    with zipfile.ZipFile('review.zip','w') as z:
        for i,(g,j,order) in enumerate(cases()):
            if i%8==0:
                out=Image.new('RGB',(1040,2000),'#f6f4ed')
                draw=ImageDraw.Draw(out)
                h=read(g+'_hashes')
                ps=read('holdout' if g=='fresh' else g)
            y=i%8*246
            title=str(i)+'   '+ps[j]['text']
            draw.multiline_text((12,y+1),'\n'.join(textwrap.wrap(title,115)[:3]),font=font,spacing=1,fill='#143534')
            k=f'{j:02d}-1'
            for col,m in enumerate(order):
                f=Path(g,m,k+'.png')
                assert sha(f.read_bytes())==h[m][k][0]
                with Image.open(f) as im:out.paste(im.resize((192,192),Image.Resampling.LANCZOS),(10+col*207,y+51))
            if i%8==7:
                f='panel'+str(i//8)+'.jpg'
                draw.text((12,1971),'Second seed · Photo and annotation credits in the corresponding gallery',font=font,fill='#143534')
                out.save(f,quality=82)
                z.writestr(zipfile.ZipInfo(f),Path(f).read_bytes())
def report():
    ratings=Path('ratings.txt').read_text().split()
    assert len(ratings)==24
    scores={m:Counter() for m in methods}
    rows=[]
    for i,(g,j,order) in enumerate(cases()):
        assert len(ratings[i])==5 and set(ratings[i])<=set('MFC')
        grades=dict(zip(order,ratings[i]))
        for m,r in grades.items():scores[m][r]+=1
        rows.append(dict(group=g,key=f'{j:02d}-1',ratings=grades))
    print(scores)
    save('review',dict(scores=scores,rows=rows))
if __name__=='__main__':
    if '--report' in sys.argv:report()
    else:render()
