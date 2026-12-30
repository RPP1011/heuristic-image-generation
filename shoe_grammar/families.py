"""A post hoc look at recursive extension and two less reliable interpretations."""
import json
from pathlib import Path
from PIL import Image,ImageDraw
import numpy as np
from evaluate import render
from gallery import font

def family():
    data=json.loads(Path('shoe_atlas.html').read_text().split('const data=')[1].split(';\nconst {summary')[0])
    page=Image.new('RGB',(1230,1024),'#f6f5ef')
    d=ImageDraw.Draw(page)
    ink='#142e39'
    muted='#455e67'
    d.text((46,28),'What the grammar found',font=font(43,True),fill=ink)
    d.text((48,94),'Orange marks one use of a learned rule. The first three rules build on each other.',font=font(23),fill=muted)
    for j,(code,desc,cls) in enumerate([(31,'Three disks',4),(51,'Four disks',4),(160,'Five disks',4),
                                      (102,'Sloping rear',1),(35,'Thin segment',3)]):
        y=163+j*157
        d.line((45,y-11,1185,y-11),fill='#c2cfcc',width=1)
        d.text((48,y+12),desc,font=font(27,True),fill=ink)
        d.text((48,y+51),f'Rule {code}',font=font(21,True),fill='#b6400e')
        counts=data['summary']['prevalence'][code-8]
        d.text((48,y+92),f"{counts[cls]}/{sum(counts)}  {data['names'][cls].lower()}",font=font(19),fill=muted)
        for k,(idx,active) in enumerate(data['examples'][str(code)][:5]):
            grid=np.full((64,64,3),255,np.uint8)
            grid[render(data['scenes'][str(idx)][1])]=[156,177,188]
            grid[render(active)]=[232,85,25]
            tile=Image.fromarray(grid).resize((132,132),Image.Resampling.NEAREST)
            page.paste(tile,(358+k*173,y))
    d.text((48,953),'Counts show the indicated category among all test products containing the rule.',font=font(19),fill=muted)
    d.text((48,980),'These rules were selected after inspection. Each row shows the first five matching reconstructions.',font=font(18),fill=muted)
    page.save('families.png')
if __name__=='__main__':family()
