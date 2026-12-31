"""Restrict detections to subjects actually assembled by the new operation."""
from report import read,interval
import numpy as np

def main():
    traces=read('trace')
    presence=read('fresh_presence')
    targets=read('fresh_targets')
    methods=['chroma','straight','splice','triple','reference']
    subset=[(k,c) for k,objects in traces.items() if k[:2] in targets
            for c in targets[k[:2]]['wanted'].values() if c in {u[0] for u in objects}]
    groups=np.array([int(k[:2]) for k,c in subset])
    print(len(subset),'pairs',len(set(groups)),'prompts')
    for t in [.3,.5,.7]:
        a={m:np.array([presence[m+'/'+k][c]>=t for k,c in subset],int) for m in methods}
        for m in methods:
            delta=a[m]-a['chroma']
            print(t,m,a[m].sum(),'change',interval(delta,groups))
            if t==.5:
                print('gained',[k+' '+c for d,(k,c) in zip(delta,subset) if d==1])
                print('lost',[k+' '+c for d,(k,c) in zip(delta,subset) if d==-1])
if __name__=='__main__':main()
