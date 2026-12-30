"""Final PNG sensitivity to the color-word intervention. No registration across methods."""
from pathlib import Path
from PIL import Image
import numpy as np
import json
def main():
    root=Path('colors')
    prompts=json.loads((root/'prompts.json').read_text())
    def pixels(m,i,j):
        with Image.open(root/'out'/m/f'{i:02d}-{j}.png') as im:
            assert im.size==(1024,1024)
            return np.array(im.convert('RGB'),dtype=np.int16)
    rows=[]
    for i in range(0,24,2):
        for j in range(2):
            row=dict(key=f'{i:02d}-{j}',name=prompts[i]['name'])
            masks={};shifts={}
            for method in ('predicted','annotated','reference'):
                delta=pixels(method,i,j)-pixels(method,i+1,j)
                z=np.max(abs(delta),axis=2)
                shifts[method]=delta[:,:,0]-delta[:,:,2]
                masks[method]=z>24
                row[method]=dict(changed=int(masks[method].sum()),exact=int((z>0).sum()),
                    redder=int((shifts[method]>60).sum()),bluer=int((shifts[method]<-60).sum()))
            # The two atlas branches have common geometry. Compare changed pixels
            # and direction with the human map rendered at exactly the same pose.
            est=masks['predicted'];goal=masks['annotated']
            row.update(outside=int((est&~goal).sum()),missed=int((~est&goal).sum()),
                 matched=int((est&goal).sum()),same_polarity=int((est&goal&
                    (np.sign(shifts['predicted'])==np.sign(shifts['annotated']))).sum()))
            rows.append(row)
    total=lambda k:sum(r[k] for r in rows)
    common=total('matched')
    result=dict(n=len(rows),median_changed_fraction={m:float(np.median([r[m]['changed'] for r in rows])/1024**2)
             for m in ('predicted','annotated','reference')},outside_fraction=total('outside')/(total('outside')+common),
             missed_fraction=total('missed')/(total('missed')+common),
             sign_agreement=total('same_polarity')/common,
             mean_overlap=float(np.mean([r['matched']/max(1,r['matched']+r['outside']+r['missed']) for r in rows])))
    print(result)
    Path('changes.json').write_text(json.dumps(dict(summary=result,rows=rows),indent=2)+'\n')
if __name__=='__main__':main()
