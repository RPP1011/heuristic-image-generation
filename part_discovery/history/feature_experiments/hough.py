"""Explicit supervised control. Learn where features vote for annotated wheel pixels."""
from model import *
def fit_votes(X,Y):
    result={}
    for level,bins in enumerate([992,2000]):
        a=X[:,:,level]
        yes=[];total=[]
        for p,q in [(slice(None),slice(None))]+links():
            src=a[:,p].ravel()
            truth=Y[:,q].ravel()
            yes.append(np.bincount(src[truth],minlength=bins))
            total.append(np.bincount(src,minlength=bins))
        yes=np.array(yes);total=np.array(total)
        def ratio(hits,n,alpha):
            prior=hits.sum(1,keepdims=True)/n.sum(1,keepdims=True)
            return np.log((hits+alpha*prior)/(n+alpha)/prior).astype('f')
        def pool(d):return d[1:].reshape(3,8,-1).sum(1)
        result[f'field{level}']=ratio(yes,total,256)
        result[f'pool{level}']=ratio(pool(yes),pool(total),8*256)
        result[f'positive{level}']=yes
        result[f'total{level}']=total
    return result
def scores(X,st):
    center=sum(st[f'field{l}'][0,X[:,:,l]] for l in [0,1])*.5
    result={'hough_center':center}
    for arm in ['pooled','ordered']:
        s=center.copy()
        for r in range(3):
            votes=np.zeros_like(s);mass=np.zeros(M,'f')
            for j,(p,q) in enumerate(links()[8*r:8*r+8]):
                for l in [0,1]:
                    table=st[f'pool{l}'][r] if arm=='pooled' else st[f'field{l}'][1+8*r+j]
                    votes[:,q]+=table[X[:,p,l]]
                mass[q]+=2
            s+=votes/np.maximum(mass,1)
        result['hough_'+arm]=s/4
    return result
def main():
    groups=load('groups')
    train=groups['extra']
    X=gather(train);Y=labels(train,load('targets'))
    info('labeled sites',int(Y.sum()),len(Y))
    params=fit_votes(X,Y);np.savez_compressed('hough.npz',**params)
    info('voting rules frozen')
    pred={}
    for g in ['cal','cars','bikes','reserve']:
        ids=groups[g]
        while not all(Path(f'cache/{i}.npz').exists() for i in ids):time.sleep(3)
        for ii in batches(ids,16):
            v=scores(gather(ii),params)
            for j,i in enumerate(ii):
                pred[i]={k:point(w[j]) for k,w in v.items()}
        info(g)
    save('votes',pred)
if __name__=='__main__':main()
