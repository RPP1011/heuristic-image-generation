"""Create the standalone gallery and contact sheet from archived RGB arrays."""
from pathlib import Path
import numpy as np,json,cv2,base64,hashlib
R=Path('round4')
def read(f):return json.loads((R/(f+'.json')).read_text())
def encode(a):return 'data:image/png;base64,'+base64.b64encode(cv2.imencode('.png',a[:,:,::-1])[1]).decode()
names=['ar','mixture','tree','independent','observed']
images={}
for k in names:
    a=np.load(R/(k+'_images.npz'))['rgb']
    assert a.shape==(64,168,168,3)
    stats=read(k+'_scores')
    assert hashlib.sha256(a.tobytes()).hexdigest()==stats['sha256_rgb']
    images[k]=[encode(v) for v in a]
    if k!='observed':
        for split in ['validate','confirm']:
            d=stats[split];np.testing.assert_allclose(d['mean'],np.mean(d['per_image']))
for k in ['ar','mixture']:
    images[k+'_scramble']=[encode(v) for v in np.load(R/(k+'_scramble.npz'))['rgb']]
    assert read(k+'_scramble')['max_diff']<1.e-7
for k in ['ar','mixture','tree']:
    assert np.allclose(read(k+'_scores')['validate']['per_image'],read('controls')['validate'][k]['per_image']) if k!='ar' else True
images['ids']=read('ar_scramble')['ids'][:12]
(R/'generative_priors.html').write_text((R/'template.html').read_text().replace('DATA_HERE',json.dumps(images,separators=(',',':'))))
(R/'work').mkdir(exist_ok=True)
(R/'work'/'preview.json').write_text(json.dumps({k:v[:4] for k,v in images.items()}))
