"""First seed, eight evenly spaced cases including errors. Trace every donor."""
from bind import *
from PIL import Image,ImageDraw,ImageFont
from plan import save
def main():
    info=read('binding_rows');ps=info['prompts'];assert ps==pairs()
    rows={(q['method'],q['key']):q for q in info['rows']}
    catalog={r['image']:r for r in read('sources')+read('extra_sources')}
    sheet=Image.new('RGB',(1632,2024),'#f4f1e9')
    d=ImageDraw.Draw(sheet);credits=[]
    def label(x,y,v,n=16):d.text((x,y),v,font=ImageFont.truetype('DejaVuSans-Bold.ttf',n),fill='#143c39')
    for j,m in enumerate(['atlas','partition','infill','reference']):
        label(12+j*404,9,'SANA-Sprint' if m=='reference' else m.title(),20)
    methods=['atlas','partition','infill','reference']
    for idx,i in enumerate(np.linspace(0,len(ps)-1,8,dtype=int)):
        p=ps[i];k=f'{i:02d}-0';key=f"{p['original']:02d}-0"
        y=47+idx*242
        label(12,y,f"{i+1}    A    {p['before']}           B    {p['text']}")
        record=dict(prompt=p,methods={});credits.append(record)
        for j,m in enumerate(methods):
            dest=Path('swap','fresh/reference' if m=='reference' else m)
            a=dest/(k+'a.png') if m=='partition' else Path('confirm',m,key+'.png')
            used=set()
            for side,f in enumerate([a,dest/(k+'.png')]):
                assert sha(f.read_bytes())==rows[m,k]['hashes'][side]
                x=12+j*404+side*196
                with Image.open(f) as im:sheet.paste(im.resize((192,192),Image.Resampling.LANCZOS),(x,y+27))
                s=p['text' if side else 'before'];seed=p['seeds'][0]
                if m=='partition':
                    for u,t in enumerate(s.split(' and ')):
                        used.update(v['id'] for v in atlas().plan(t,seed+u*937,'atlas')['sources'])
                if m in ('infill','atlas'):
                    q=draw(s,seed,m)
                    used.update(q['sources'])
                    used.update(v['id'] for v in (q['backdrop'] or {}).get('sources',[]))
                    used.update(d['source'] for l in q['layers'] for d in l.get('neighbors',[]))
                    used.update(v['id'] for v in q.get('atlas',{}).get('sources',[]))
            record['methods'][m]=[catalog[i] for i in sorted(used)]
    label(12,1980,'A then B within each method   /   COCO annotations CC BY 4.0   /   Adaptations CC BY-SA 2.0   /   changes.json',14)
    sheet.save('changes.jpg',quality=89);save('changes',credits)
    print('CHANGES')
if __name__=='__main__':main()
