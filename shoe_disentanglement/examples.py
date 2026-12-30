# Create a labeled grid of raw sampler results with ImageMagick.
import subprocess,json
from pathlib import Path
data=json.loads(Path("examples.json").read_text())
args=['convert','-size','1220x890','xc:#f6f5ef','-fill','#192d26','-font','DejaVu-Sans','-pointsize','25','-gravity','NorthWest']
def text(x,y,s):
 args.extend(['-draw',f"text {x},{y} '{s}'"])
for j,t in enumerate(['Original','Single PC','12 controls','16 controls']):text(273+238*j,22,t)
for i,r in enumerate(data):
 y=76+267*i
 text(26,y+72,['Red vs blue','Height','Width'][i])
 text(26,y+111,f"{r['size']:+.2f} SD")
 for j,key in enumerate(['base','pca','refreshed','extended']):
    x=248+238*j
    args.extend(['(','-size','64x64','-depth','8','rgba:'+key+str(r["type"])+'.raw','-sample','208x208',')','-geometry',f'+{x}+{y}','-composite'])
    if j:
        actual=r[key][r['index']]
        text(x+63,y+214,f'{actual:+.2f}')
    else:text(x+36,y+214,['Heels','Sneakers','Tall boots'][i])
subprocess.run(args+['edits.png'],check=True)
