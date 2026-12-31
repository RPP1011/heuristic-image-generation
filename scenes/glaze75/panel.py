"""A fixed visual check. Reveal the shuffled column identities after recording ratings."""
from plan import read,save,sha
import random,sys
from PIL import Image,ImageDraw,ImageFont
from pathlib import Path
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED
def build():
    methods=['joint','extend','glaze','reference','pigment']
    rng=random.Random(752091)
    ps=read('natural')
    h=read('natural_hashes')
    h['pigment']=read('study/natural/natural_hashes')['pigment']
    out={}
    with ZipFile('review.zip','w') as z:
        for b in range(4):
            im=Image.new('RGB',(1216,1144),'#f5f2ec')
            for i in range(4):
                n=4*b+i;k=f'{6*n:02d}-0'
                order=rng.sample(methods,len(methods))
                out[k]=order
                ImageDraw.Draw(im).text((16,286*i+7),k+'    '+ps[6*n]['text'],fill='#203835',font=ImageFont.truetype('DejaVuSans-Bold.ttf',20))
                for j,m in enumerate(order):
                    root=Path('study/natural') if m=='pigment' else Path('.')
                    f=root/'natural'/m/(k+'.png')
                    assert sha(f.read_bytes())==h[m][k][0]
                    with Image.open(f) as pic:im.paste(pic.resize((232,232),Image.Resampling.LANCZOS),(12+240*j,286*i+42))
            f=Path(f'panel{b}.jpg');im.save(f,quality=91)
            z.writestr(ZipInfo(f.name),f.read_bytes())
        for f in ('FLUENT-LICENSE.txt','sources.json','extra_sources.json'):
            z.writestr(ZipInfo('credits/'+f),Path(f).read_bytes(),compress_type=ZIP_DEFLATED)
    save('shuffle',out)
def report():
    scores=read('ratings');key=read('shuffle')
    assert set(scores)==set(key)
    out={}
    for k,labels in scores.items():
        assert len(labels)==5 and all(x in 'MUC' for x in labels)
        for m,r in zip(key[k],labels):
            d=out.setdefault(m,dict(M=0,U=0,C=0))
            d[r]+=1
    save('review',out)
    print(out)
if __name__=='__main__':
    if '--report' in sys.argv:report()
    else:build()
