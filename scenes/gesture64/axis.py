"""Recover the aspect ratio of each matched training box without reading photos."""
from plan import save
from gesture import atlas
from collections import defaultdict
import json,zipfile
import numpy as np
def main():
    poses={i:(v,xy,props) for i,v,xy,_,props in atlas().poses if props}
    base={}
    with zipfile.ZipFile('anno.zip') as z:
        kp=json.load(z.open('annotations/person_keypoints_train2017.json'))
        for row in kp['annotations']:
            i=row['image_id']
            if i not in poses:continue
            q=np.array(row['keypoints']).reshape(17,3)[[0]+list(range(5,17)),:2]
            origin=q[7:9].mean(0)
            scale=np.linalg.norm(q[1:3].mean(0)-origin)
            if scale and np.abs((q-origin)/scale-poses[i][1]).max()<.00006:base[i]=(origin,scale)
        del kp
        obj=json.load(z.open('annotations/instances_train2017.json'))
    names={r['id']:r['name'] for r in obj['categories']}
    ratios=defaultdict(dict)
    for row in obj['annotations']:
        i=row['image_id'];n=names[row['category_id']]
        if i not in base or n not in poses[i][2]:continue
        a,s=base[i];x,y,w,h=row['bbox']
        v=[(x+w/2-a[0])/s,(y+h/2-a[1])/s,max(w,h)/s]
        if np.abs(np.subtract(v,poses[i][2][n][2:])).max()<.00006:ratios[i][n]=round(w/h,4)
    print(sum(map(len,ratios.values())),sum(len(r[2]) for r in poses.values()))
    save('axis',ratios)
    print('AXIS')
if __name__=='__main__':main()