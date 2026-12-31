"""Rerender just the changed prompts and verify both seeds. Reuse verified unchanged Guard images."""
from reading import Reading,normalize_subjects
from plan import read,save,sha
from stream import encode
from draw import embed
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from collections import Counter
import os
def run():
    e=Reading()
    h={};cases=[];credits={}
    baseline=read('focus_guard')
    out=Path('focus/reading');out.mkdir(exist_ok=True)
    for q in read('focus'):
        i=q['index']
        changed=q['text']!=normalize_subjects(q['text'])
        if changed:cases.append(q)
        for j,seed in enumerate(q['seeds']):
            k=f'{i:02d}-{j}'
            src=Path('focus/guard',k+'.png')
            dest=out/src.name
            assert sha(src.read_bytes())==baseline[k]['sha']
            if changed:
                p=e.plan(q['text'],seed)
                assert Counter(l['kind'] for l in p['layers'])==Counter(q['pair'])
                assert len(p['layout']['steps'])==2
                b=encode(e.render(p))
                dest.write_bytes(b)
                if not j:credits[k]=embed(e,p)['credits']
            else:
                b=src.read_bytes()
                dest.write_bytes(b)
            h[k]=[sha(b),0]
    save('focus_read_hashes',dict(reading=h))
    sheet=Image.new('RGB',(976,80+len(cases)*153),'#f7f4ed')
    d=ImageDraw.Draw(sheet)
    def label(x,y,t,n):d.text((x,y),t,font=ImageFont.truetype('DejaVuSans.ttf',n),fill='#193436')
    for j,t in enumerate(['Original','Reading','SANA-Sprint']):label(14+156*j,14,t,20)
    for n,q in enumerate(cases):
        k=f"{q['index']:02d}-0"
        y=52+n*153
        for j,m in enumerate(['guard','reading','reference']):
            with Image.open(Path('focus',m,k+'.png')) as im:sheet.paste(im.resize((142,142)),(14+156*j,y))
        label(490,y+28,q['text'],14)
        label(490,y+62,normalize_subjects(q['text']),14)
    label(14,sheet.height-27,'Program text before and after parsing. COCO and LVIS CC BY 4.0. Adaptations CC BY-SA 2.0. Credits in read_sources.json.',13)
    sheet.save('reading.jpg',quality=88)
    # Add credits for the original foreground.
    all_ids={i for k in credits for l in baseline[k]['layers'] if 'figure' not in l for i in l['images']}
    credits['original']=[r for r in read('sources')+read('extra_sources') if r['image'] in all_ids]
    save('read_sources',credits)
if __name__=='__main__':run()
