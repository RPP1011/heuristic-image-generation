"""Estimate candidate arrangements using non-crowd COCO train instances only."""
import json,zipfile
from pathlib import Path
import numpy as np
from plan import save,sha
def train():
    with np.load('corpus.npz',allow_pickle=False) as z:ids=z['ids']
    with zipfile.ZipFile('anno.zip') as z:
        rows=json.load(z.open('annotations/instances_train2017.json'))
    shapes={x['id']:(x['width'],x['height']) for x in rows['images']}
    groups={i:[] for i in shapes}
    for a in rows['annotations']:
        i=a['image_id'];w,h=shapes[i]
        if a['iscrowd'] or a['area']<.0025*w*h:continue
        x,y,b,d=a['bbox']
        groups[i].append((a['area'],a['category_id'],(x+b*.5)/w,(y+d*.5)/h,b/w,d/h))
    grid=np.zeros((len(ids),9,5),'uint8')
    for j,i in enumerate(ids):
        for k,(_,t,x,y,b,d) in enumerate(sorted(groups[i],reverse=True)[:9]):
            grid[j,k]=[t,*np.rint(np.clip([x,y,b,d],0,1)*255)]
    np.savez_compressed('space.npz',grid=grid)
    info=dict(used=int(np.count_nonzero(grid[:,:,0])),scenes=int(np.count_nonzero(grid[:,0,0])),sha=sha(Path('space.npz').read_bytes()))
    print(info)
    save('space_fit',info)
if __name__=='__main__':train()
