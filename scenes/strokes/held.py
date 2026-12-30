"""Index all held-out nouns using their first seed, with the same reduced evidence as the viewer."""
import json,io
from pathlib import Path
from build import packed
from PIL import Image,ImageFont,ImageDraw
def main():
    prompts=json.loads(Path('prompts.json').read_text())
    page=Image.new('RGB',(1520,1760),'#f9f7ef')
    draw=ImageDraw.Draw(page)
    def label(x,y,s,n,b=False):
        font=ImageFont.truetype('DejaVuSans'+('-Bold' if b else '')+'.ttf',n)
        draw.text((x,y),s,font=font,fill='#1c3937')
    label(25,16,'When the subject has no examples',31,True)
    label(25,65,'Each triplet shows lexical transfer, the same engine with examples, and SANA-Sprint. First seed of all 24 prompts.',19)
    with packed('archive') as ar:
        trace={int(r['key'][:2]):r['program'] for r in map(json.loads,ar.extractfile('traces.jsonl'))
               if r['method']=='transfer' and r['key'].endswith('0')}
    with packed('previews') as a:
        names={Path(m.name).stem:m for m in a}
        for i,p in enumerate(prompts[24:48]):
            x=25+497*(i%3);y=110+199*(i//3)
            donor=', '.join(o['name'] for o in trace[i+24]['objects']) or 'no match'
            label(x,y,p['target']+'   /   '+donor,18,True)
            s=Image.open(io.BytesIO(a.extractfile(names[f'{i+24:02d}-0']).read())).convert('RGB')
            for j in range(3):
                u=(j+3)*256
                page.paste(s.crop((u,0,u+256,256)).resize((153,153),Image.Resampling.LANCZOS),(x+j*156,y+30))
    label(25,1713,'Labels show the requested name and its substitute. Sketches adapted from Google Quick, Draw! under CC BY 4.0.',17)
    page.save('held.jpg',quality=86)
if __name__=='__main__':main()
