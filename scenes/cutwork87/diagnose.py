"""Exploratory diagnosis of losses between planning and visible detections."""
from plan import read,save
from manifest import METHODS
def audit():
    out={}
    for g,label,low,high in [('fresh','broad',0,96),('natural','new',16,32),('focus','depth',0,32)]:
        keys=[f'{i:02d}-{j}' for i in range(low,high) for j in range(2)]
        data=read(g+'_boxes')
        r=out[label]={}
        for m in METHODS[:-1]:
            rows=read(g+'_'+m)
            parts=[t for k in keys for t in rows[k]['layers']]
            slots=[]
            for k in keys:
                if m+'/'+k not in data:continue
                p=rows[k]
                for kind,(confidence,_) in data[m+'/'+k].items():
                    matching=[j for j,l in enumerate(p['layers']) if l['kind']==kind]
                    visible=sum(t['visible'] for t in p['coverage'] if t['index'] in matching)
                    slots.append((k,kind,len(matching),confidence>=.5,visible))
            planned=[q for q in slots if q[2]]
            misses=[q for q in planned if not q[3]]
            small=[q for q in planned if q[4]<1024**2*.02]
            r[m]=dict(images=len(keys),layers=len(parts),cropped=sum(t['cut']>0 for t in parts),
                    fractured=sum(t['solid']<.8 for t in parts),
                    explicit=sum(any(t.get('word') for t in rows[k]['layers']) for k in keys),
                    targets=len(slots),planned=len(planned),missed=len(misses),small=len(small),
                    small_misses=sum(not q[3] for q in small),
                    missing_roles=[[k,c] for k,c,n,*_ in slots if not n],
                    failed=[[k,c,v] for k,c,n,d,v in misses])
        for m in ['placed','cutwork']:
            before='unfiltered' if m=='placed' else 'placed'
            sets=[{(k,c) for k in keys for c,(score,_) in data.get(t+'/'+k,{}).items() if score>=.5} for t in [before,m]]
            r[before+'_to_'+m]=dict(gained=sorted(sets[1]-sets[0]),lost=sorted(sets[0]-sets[1]))
    save('diagnosis',out)
    for label in out:
        for m in ('unfiltered','placed','cutwork'):
            print(label,m,{k:v for k,v in out[label][m].items() if type(v)==int})
if __name__=='__main__':audit()
