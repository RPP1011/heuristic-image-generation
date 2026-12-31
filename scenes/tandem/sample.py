"""Export a single 1024 px image and the operations behind it."""
import argparse,json
from pathlib import Path
from render import draw,browser
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('text')
p.add_argument('--seed',type=int,default=9471)
p.add_argument('--style',choices=['tailor','apart','tandem','prototype'],default='tandem')
p.add_argument('--out',type=Path,default=Path('drawing.png'))
a=p.parse_args()
if not (0<=a.seed<2**32 and 0<len(a.text.strip())<=350 and a.out.suffix=='.png'):p.error('Check text, seed or output extension')
with browser('prototype' if a.style=='prototype' else 'tandem') as page:
    png,program,ms=draw(page,a.text,a.seed,a.style)
a.out.parent.mkdir(parents=True,exist_ok=True)
a.out.write_bytes(png)
a.out.with_suffix('.json').write_text(json.dumps(program,indent=2)+'\n')
print(a.out,round(ms,1),'ms after loading',[(o['pose'],o['id']) for o in program['plan']['tailor']['people']])
