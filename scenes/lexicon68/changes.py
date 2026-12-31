"""Trace broad and stress-set Lexicon changes and illustrate a deterministic sample before scoring."""
from PIL import Image,ImageDraw,ImageFont
from plan import read,sha
from pathlib import Path
import json,io
from selective import accept

def changes():
    sheet=Image.new('RGB',(1280,2500),'#f7f5ef')
    pen=ImageDraw.Draw(sheet)
    def label(x,y,s,n=17,bold=False):
        font=ImageFont.truetype('DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf',n)
        pen.text((x,y),s,font=font,fill='#163331')
    label(20,12,'What changed when the parser found a new word?',33,True)
    label(20,63,'Seed A   /   Every fourth prompt with a new mapping in each set, capped at five per set',18)
    for i,t in enumerate(['Vista','Lexicon','SANA-Sprint','Decision and evidence']):label(20+230*i,107,t,20,True)
    idx=0;rows=[]
    for g in ['fresh','focus']:
        captions=read('holdout' if g=='fresh' else g)
        hashes=read(g+'_hashes')
        v=read(g+'_lexicon')
        w=read(g+'_vista')
        ids=[k for k,p in sorted(v.items()) if k.endswith('0') and p['bindings']]
        for k in ids:
            p=v[k];b=p['bindings'];t=captions[int(k[:2])]['text']
            rows.append(dict(group=g,key=k,text=t,bindings=b,accepted=all(map(accept,b)),
                before=[q['kind'] for q in w[k]['layers']],after=[q['kind'] for q in p['layers']]))
            if k not in ids[::4][:5]:continue
            y=149+idx*228;idx+=1
            for j,m in enumerate(['vista','lexicon','reference']):
                raw=Path(g,m,k+'.png').read_bytes()
                assert sha(raw)==hashes[m][k][0]
                with Image.open(io.BytesIO(raw)) as im:sheet.paste(im.resize((216,216),Image.Resampling.LANCZOS),(20+j*230,y))
            label(710,y+6,g.upper()+'  '+k[:2]+'   /   '+('Accepted' if all(map(accept,b)) else 'Selective abstains'),16,True)
            import textwrap
            label(710,y+36,'\n'.join(textwrap.wrap(t,52)[:3]),18)
            for j,z in enumerate(b[:2]):
                label(710,y+120+42*j,z['phrase']+' → '+z['target'],17,True)
                a=z.get('ancestry');c=z.get('caption')
                reason=' → '.join(a['path']) if z['source']=='ancestry' else f"{c['hits']} of {c['images']} images contain {c['kind']}" if c else 'Modifier'
                label(710,y+141+42*j,reason[:68],14)
    sheet=sheet.crop((0,0,1280,195+idx*228))
    ImageDraw.Draw(sheet).text((20,sheet.height-31),'COCO and LVIS CC BY 4.0  ·  Artwork CC BY-SA 2.0  ·  Sources in galleries  ·  WordNet 3.0',fill='#163331',font=ImageFont.truetype('DejaVuSans.ttf',15))
    sheet.save('changes.jpg',quality=89)
    Path('changes.json').write_text(json.dumps(rows,indent=1)+'\n')
if __name__=='__main__':changes()
