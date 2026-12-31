"""Test whether scene detections still occur after deleting the target, and where they land."""
from report import read,interval
from pathlib import Path
import numpy as np,json

def iou(a,b):
    def area(a):return max(0,a[2]-a[0])*max(0,a[3]-a[1])
    inter=area([max(a[0],b[0]),max(a[1],b[1]),min(a[2],b[2]),min(a[3],b[3])])
    return inter/max(1,area(a)+area(b)-inter)
def test():
    isolated=read('isolated')['contour']
    removed=read('removed')['contour']
    assert isolated.keys()==removed.keys()
    detections=read('natural_boxes')
    solo=read('recognition')
    absent=read('absent_scores')
    matrix=[];ids=[]
    for k,row in sorted(removed.items()):
        h,name=k.split('/')
        s,b=detections['contour/'+h][name]
        a=solo[isolated[k]['sha']].get(name,0.)>=.5
        alive=s>=.5
        ghost=absent[row['sha']].get(name,0.)>=.5
        aligned=alive and iou(b,row['box'])>=.5
        matrix.append([a,alive,ghost,aligned,alive and not a and ghost,alive and not a and aligned and not ghost])
        ids.append(int(k[:2]))
    x=np.int32(matrix)
    out=dict(zip(['isolated','scene','after_removal','localized','gains_persisting','gains_localized_and_absent_after_removal'],x.sum(0).tolist()))
    out.update(n=len(ids),scene_minus_removal=interval(x[:,1]-x[:,2],np.array(ids),True,24))
    Path('control.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':test()
