"""Simple image-domain check, before interpreting an embedding score."""
from pathlib import Path
from PIL import Image
import json,hashlib
import numpy as np
def main():
    manifest={k:h for h,k in (r.split() for r in Path('hashes.txt').read_text().splitlines())}
    rows={}
    for k,h in manifest.items():
        if int(k.split('/')[1][:2])>=32:continue
        f=Path('out')/k
        assert hashlib.sha256(f.read_bytes()).hexdigest()==h
        with Image.open(f) as im:
            pixels=np.array(im.convert('RGB').resize((128,128),Image.Resampling.BOX))/255.
        l=pixels@np.array([.2126,.7152,.0722])
        rows[k]=dict(luma=float(l.mean()),chroma=float(np.mean(pixels[:,:,0]-pixels[:,:,2])),
                     dark=float((l<.08).mean()),bright=float((l>.96).mean()))
    assert len(rows)==384
    Path('photometry.json').write_text(json.dumps(rows,indent=1)+'\n')
if __name__=='__main__':main()
