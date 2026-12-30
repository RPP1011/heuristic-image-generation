from evaluate import *
from relations import OFF
from pathlib import Path
from base64 import b64encode
def build():
    p=merged();t=load('verdict');z=load('details')
    f=load('fine_points')
    a=np.load('sketch.npz')
    groups=load('groups')
    cases={}
    for j,i in enumerate(a['ids']):
        i=str(i)
        pts={k:[round(v[0],7),round(v[1],7),int(v[2]),round(v[3],8),int(t[i][k])] for k,v in p[i].items()}
        for k,v in f[i].items():
            if k=='available':continue
            pt=v['point']
            pts['fine'+k]=[round(pt[0],7),round(pt[1],7),int(pt[2]),round(pt[3],8),int(v['hit'])]
        cases[i]=dict(j=j,p=pts,share=round(z[i]['frac'],7),sites=z[i]['available'],terms=[[a,b,c,round(v,9),round(w,9)] for a,b,c,v,w in z[i]['terms']],bias=z[i]['bias'])
    data=dict(cases=cases,groups={k:groups[k] for k in ('cars','reserve','bikes')},offsets=OFF,
              edge=b64encode(a['edges'].tobytes()).decode(),mask=b64encode(a['masks'].tobytes()).decode())
    Path('wheel_relations.html').write_text(Path('viewer.html').read_text().replace('/*DATA*/',json.dumps(data,separators=(',',':'),allow_nan=False)))
if __name__=='__main__':build()
