"""Compare intensity jumps along the same cuts, including an unsplit control."""
from whole import *
from report import interval
def jump(pic,g):
    edges=[];background=[]
    for a in [0,1]:
        left,right=np.take(g,range(191),a),np.take(g,range(1,192),a)
        ok=(left>=0)&(right>=0)
        differences=np.abs(np.diff(gray(pic),axis=a))
        edges.extend(differences[(left!=right)&ok])
        background.extend(differences[(left==right)&ok])
    if len(edges)==0:return None
    return [float(np.mean(edges)),float(np.mean(background)),len(edges)]
def main():
    e=Whole()
    rows=[]
    for p in read('focus')[::2]:
        for j,seed in enumerate(p['seeds']):
            q=e.plan(p['text'],seed)['layers'][0]
            g=region(e.lib,q['donors'][0])
            t=dict(term=p['term'],seed=seed)
            for m in ['intact','all','learned_all','scrambled','whole']:
                pic=whole(e.lib,q,True) if m=='whole' else compose(e.lib,q,m,True)[0]
                t[m]=jump(pic,g)
            if t['whole']:rows.append(t)
    print(len(rows),'layers')
    means={}
    for m in ['intact','all','learned_all','scrambled','whole']:
        means[m]=np.mean([t[m] for t in rows],0).round(4).tolist()
    print(means)
    save('seams',dict(means=means,rows=rows))
if __name__=='__main__':main()