"""Create a grid of actual browser samples, without photographs or model downloads."""
from build import root,build
import subprocess,tempfile
from pathlib import Path
import json
build()
source=(root/'factor_lab.html').read_text().split('<script>')[1].split('const $=')[0]
rows=[[0,123,125],[1,123,125],[2,123,125],[3,123,125],[4,123,125],[5,123,125]]
with tempfile.TemporaryDirectory() as tmp:
    js=source+'\nconst fs=require("fs");const rows='+json.dumps(rows)+""";
    for(let [cat,x,y] of rows){
     const a=drawShoe(cat,x),b=drawShoe(cat,y);
     for(let j=0;j<7;j++){
       const o=swap(a,b,types.map((_,i)=>j===1||i===j-2));
       fs.writeFileSync(cat+'-'+j+'.raw',Uint8ClampedArray.from(o.out,v=>v*255));
     }
    }
    """
    subprocess.run(['node'],input=js.encode(),cwd=tmp,check=True)
    args=['convert','-size','1320x1120','xc:#f2f1eb','-fill','#1b3830','-gravity','NorthWest','-font','DejaVu-Sans','-pointsize','20']
    for j,title in enumerate(['A','B','Geometry','Pigment','Shading','Material','Texture']):
        args.extend(['-draw',f"text {135+j*168+80-5.7*len(title)},26 '{title}'"])
    for y,title in enumerate(['Sneakers','Heels','Ankle boots','Sandals','Tall boots','Flats']):
        args.extend(['-draw',f"text 12,{144+y*170} '{title}'"])
        for j in range(7):
            args.extend(['(','-size','64x64','-depth','8','rgb:'+str(Path(tmp)/f'{y}-{j}.raw'),'-sample','160x160',')','-geometry',f'+{135+j*168}+{68+y*170}','-composite'])
    subprocess.run(args+[str(root/'swaps.png')],check=True)
