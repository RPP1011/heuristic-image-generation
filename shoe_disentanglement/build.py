from pathlib import Path
import json,viewer
folder=Path('run')
state=json.loads((folder/'history.json').read_text())
data=dict(bank=viewer.unpack(folder/'bank.npz'),models=[viewer.unpack(folder/state['active'][str(c)]) for c in range(6)],maps=json.loads(Path('maps.json').read_text()))
source=Path("template.html").read_text().split('<script>')[1].split('const seed=')[0]
source=source.replace('gain,noise,rng){','gain,noise,rng,show=true){').replace('if(n===64)trace','if(n===64&&show)trace').replace('texture=true){','texture=true,show=true){').replace('refine(mid,32,gain,noise,rng)','refine(mid,32,gain,noise,rng,show)')
source=source.replace('__WEIGHTS__',json.dumps(data,separators=(',',':')))
doc=Path('shell.html').read_text().replace('__RENDER__',source).replace('__SOLVER__',Path('solver.js').read_text()).replace('__APP__',Path('app.js').read_text())
Path('shoe_controls.html').write_text(doc)
