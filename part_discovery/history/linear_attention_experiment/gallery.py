"""Create a standalone viewer from the measured outputs. Images are the exact 8-bit samples."""
import json,base64,numpy as np
from pathlib import Path
from denoise import *
def gallery():
    data={}
    for k in ['photos','digits']:
        d=np.load(k+'.npz')
        images={}
        for m in MODES:
            a=np.load(k+'/'+m+'.npz')['x']
            images[m]=base64.b64encode(a.tobytes()).decode()
        data[k]={'images':images,'names':list(map(str,d['names'])),'count':len(a)//len(d['names']),
                  'report':json.load(open(k+'/results.json'))}
    Path('attention_comparison.html').write_text(Path('viewer.html').read_text().replace('/*DATA*/',json.dumps(data,separators=(',',':'))))
if __name__=='__main__':gallery()
