"""Build the offline interactive decoder and missing-region comparison."""
from round3.shared import source,target,cases
from prequant import prequant
from encode_cpu import words
from pathlib import Path
import json,cv2,base64,numpy as np
R=Path('round3')
def b64(a):return base64.b64encode(a.tobytes()).decode()
def png(rgb):return 'data:image/png;base64,'+b64(cv2.imencode('.png',rgb[:,:,::-1])[1])
def build():
    with np.load('round2/inverse/continuous.npz') as d:
        data=dict(W=b64(d['full0'].astype('<f4')),bias=d['full1'].tolist(),examples=[],crops=[])
    rows=cases('validate')
    with np.load(R/'expand/full_images.npz') as ar:
        images={k:ar[k][:4] for k in ['primary','baseline71','budget71']}
    for n,(i,y,x) in enumerate(rows[:4]):
        rgb=source(i);z=prequant(rgb,168)
        data['examples'].append(dict(i=i,z=b64(z.astype('<f4')),ids=words(rgb,168).ravel().tolist(),source=png(target(i)),**{k:png(v[n]) for k,v in images.items()}))
    with np.load(R/'work/control_validate.npz') as ar:
        preds={k:ar[k] for k in ['truth','harmonic']}
    for k in ['appearance','expand','structure']:
        with np.load(R/k/'predictions.npz') as ar:preds[k]=ar['primary']
    for n,(i,y,x) in enumerate(rows):
        im=target(i)
        im[y:y+36,x:x+36]=127
        data['crops'].append(dict(i=i,y=y,x=x,mask=png(im),**{k:png(v[n]) for k,v in preds.items()}))
    (R/'decoder_lab.html').write_text((R/'template.html').read_text().replace('__EXPERIMENT__',json.dumps(data,separators=(',',':'))))
if __name__=='__main__':build()
