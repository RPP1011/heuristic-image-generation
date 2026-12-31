"""Training-only text evidence and simple geometric priors for vector selection."""
from plan import read,save,features
from parts import Bank,paths
from collections import Counter
import numpy as np,cv2 as cv,math
def main():
    lib=Bank()
    ids={s['image'] for views in lib.db.values() for view in views for s in view['samples'].values()}
    freq=Counter()
    counts={}
    rows=read('../motif/bank')
    for r in rows:
        c=Counter(t for text in r['texts'] for group in features(text) for t in group)
        freq.update(c.keys())
        if r['image'] in ids:counts[r['image']]=c
    assert set(counts)==ids
    words={}
    for image,counts_i in counts.items():
        words[image]={t:round(min(7,math.log((1+len(rows))/(1+freq[t])))*math.sqrt(n/5),4)
                      for t,n in sorted(counts_i.items()) if n>1 or (' ' not in t and freq[t]>=3)}
    quality={}
    for views in lib.db.values():
        for view in views:
            for k,s in view['samples'].items():
                m=paths(lib.get(int(k))['outline'])
                _,_,stats,_=cv.connectedComponentsWithStats(m)
                connected=float(stats[1:,-1].max()/m.sum())
                aspect=abs(math.log(s['ratio']))
                # Downweight tiny fragmented pieces and extreme aspect ratios.
                quality[k]=round(.50*connected+.45*min(1,float(m.mean())/.46)
                        -.40*max(0,aspect-1.2),5)
    save('catalog',dict(words=words,quality=quality))
    print(len(rows),len(ids),len(quality),'CATALOG')
if __name__=='__main__':main()