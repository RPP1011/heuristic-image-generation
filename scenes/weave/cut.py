"""Experimental spatial synthesis. Optimize a boundary between two credited sources."""
from relay import *
def path(cost):
    # Row-wise minimum cost path with three transitions and a bend cost.
    n=len(cost)
    idx=np.arange(n)
    prev=np.empty((n,n),np.int16)
    v=cost[0].copy()
    for i in range(1,n):
        pad=np.pad(v,(1,1),constant_values=np.inf)
        moves=np.stack([pad[:-2]+.09,v,pad[2:]+.09])
        prev[i]=idx+moves.argmin(0)-1
        v=moves.min(0)+cost[i]
    seam=[int(v.argmin())]
    for i in range(n-1,0,-1):seam.append(int(prev[i,seam[-1]]))
    return seam[::-1],float(v.min()/n)
def regions(i,seed,words):
    # Give the seam a high cost near a named entity, and reward retaining that entity.
    N=64
    guard=np.zeros((N,N),'f')
    reward=guard.copy()
    labels=[]
    for name,key,mask in subjects(i,seed):
        named=relevant(name,words)
        zone=zoom(mask.astype('f'),N)
        guard=np.maximum(guard,zone*(2.0 if named else .46))
        if named:
            reward+=zone/max(75.,zone.sum())*N*.64
            labels.append(name)
    return guard,reward,sorted(set(labels))
def find(ids,seed,text):
    words=set(tokens(text))
    cases=[regions(i,seed,words) for i in ids]
    guides=[guide(image(i),256,seed) for i in ids]
    tiny=[zoom(v,64) for v in guides]
    n=64
    X=np.arange(n)[None,:]
    choices=[]
    for a,b in [(0,1),(0,2),(1,2)]:
        delta=np.linalg.norm(tiny[a]-tiny[b],axis=2)/155
        wall=delta+np.maximum(cases[a][0],cases[b][0])
        for left,right in [(a,b),(b,a)]:
            for vertical in [True,False]:
                def axis(x):return x if vertical else x.T
                A=axis(cases[left][1])
                B=axis(cases[right][1])
                reward=np.cumsum(A,axis=1)+np.cumsum(B[:,::-1],axis=1)[:,::-1]
                cost=axis(wall)+.13*((X-32)/16)**2-reward
                cost[:, :17]=np.inf
                cost[:,48:]=np.inf
                seam,value=path(cost)
                # Use a weak prior for higher ranked photos. Both sides have a minimum area.
                value+=.12*(a+b-1)
                choices.append((value,left,right,vertical,seam))
    value,left,right,vertical,seam=min(choices)
    u=256
    x=cv.resize(np.array(seam,'f')[:,None],(1,u),interpolation=cv.INTER_LINEAR)
    alpha=(np.arange(u)[None,:] < x*4).astype('f')
    if not vertical:alpha=alpha.T
    A=guides[left];B=guides[right]
    # Move local illumination gradually, keeping most detail on its original side of the cut.
    soft=cv.GaussianBlur(alpha,(0,0),2.2)[:,:,None]
    wide=cv.GaussianBlur(alpha,(0,0),14)[:,:,None]
    mix=A*soft+B*(1-soft)+(wide-soft)*cv.GaussianBlur(A-B,(0,0),8)
    rec=dict(left=left,right=right,vertical=vertical,seam=seam,area=round(float(alpha.mean()),6),
             energy=round(value,6),named=[v[2] for v in cases])
    return mix,rec
def cut(ids,seed,text):
    mix,note=find(ids,seed,text)
    # Texture comes from the remaining image and the lower-ranked spatial source.
    third=3-note['left']-note['right']
    donors=[third,max(note['left'],note['right'])]
    note['textures']=donors
    im,levels=decode(mix,[image(ids[i]) for i in donors],seed,color=.17)
    return im,[note,*levels]
if __name__=='__main__':
    import sys
    from acquire import fetch
    from draw import fixed_plan
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument('index',type=int,choices=range(96),metavar='0..95')
    ap.add_argument('--second',action='store_true')
    ap.add_argument('--out',type=Path,default=Path('cut.png'))
    args=ap.parse_args()
    plan=fixed_plan(args.index,int(args.second),'phrase')
    fetch(plan['credits'],True)
    ids=[r['image'] for r in plan['sources']]
    if not Path('masks.json').exists():save('masks',fit({r['image'] for r in read('credits')}))
    img,trace=cut(ids,plan['seed'],plan['text'])
    args.out.write_bytes(encode(img))
    args.out.with_suffix('.json').write_text(json.dumps(dict(plan,trace=trace,license='CC BY-SA 2.0, cropped, warped, combined and retextured')))
