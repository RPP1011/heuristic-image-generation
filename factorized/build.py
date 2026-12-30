"""Bundle the model and local JavaScript. Only NumPy is needed."""
import json,base64,numpy as np
from pathlib import Path
root=Path(__file__).resolve().parent

def unpack(file):
    with np.load(file) as weights:
        return {k:base64.b64encode(a.astype('<f4').tobytes()).decode() for k,a in weights.items()}

def build():
    db=[unpack(root/f'model/class{c}.npz') for c in range(6)]
    scales=(root/'model/scales.json').read_text()
    earlier=(root.parent/'shoe_disentanglement/solver.js').read_text().split('function experiment(')[0]
    js='const db='+json.dumps(db)+',scales='+scales+';\n'+earlier+(root/'model.js').read_text()
    html=(root/'page.html').read_text().replace('__MODEL__',js).replace('__APP__',(root/'app.js').read_text())
    (root/'factor_lab.html').write_text(html)
if __name__=='__main__':build()
