"""Check how the support test depends on box overlap and detector thresholds."""
from relations import SUPPORT
from report import read,interval
import numpy as np

def evaluate(row,p,threshold):
    (sa,a),(sb,b)=row[p['first']],row[p['second']]
    if min(sa,sb)<threshold:return [0]*6
    side=p['relation']=='left'
    d=int(not side)
    correct=a[d]+a[d+2]<b[d]+b[d+2]
    if not correct:return [1]+[0]*5
    if p['relation']!='on':return [1]*6
    h=min(a[3]-a[1],b[3]-b[1])
    overlap=min(a[2],b[2])-max(a[0],b[0])
    x=overlap>=.2*min(a[2]-a[0],b[2]-b[0])
    depth=(a[3]-b[1])/h
    return [1,1,int(x),int(x and depth>=-.15),int(x and -.15<=depth<=1),int(x and -.15<=depth<=.65)]

def main():
    for name in ['paired','natural']:
        prompts=read('pairs' if name=='paired' else 'natural')
        boxes=read(name+'_boxes')
        methods=read(name+'_hashes')
        ids=list(range(48)) if name=='paired' else SUPPORT
        clusters=np.repeat([prompts[i].get('pair',i) for i in ids],2)
        print(name,'both | ordered | x overlap | one-sided | cap 1 | cap .65')
        for t in [.3,.5,.7]:
            scores={}
            for m in methods:
                a=scores[m]=np.array([evaluate(boxes[f'{m}/{i:02d}-{j}'],prompts[i],t)
                    for i in ids for j in (0,1)])
                print(t,m,*a.sum(0))
            if t==.5:
                diff=scores['perch']-scores['reference']
                print('Perch minus reference',*[interval(x,clusters) for x in diff.T])
if __name__=='__main__':main()
