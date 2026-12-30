from hough import *
def main():
    st=dict(np.load('learned.npz'));w=dict(np.load('readout.npz'));ht=dict(np.load('hough.npz'))
    ids=load('round2/blind')
    hist=load('predictions');h=load('votes')
    groups=load('groups')
    pred={i:{k:v for k,v in hist[i].items() if k.startswith('ridge_') or k=='fixed'}|{'hough_ordered':h[i]['hough_ordered']} for i in hist if int(i) not in groups['cal']}
    for ii in batches(ids,8):
        x=gather(ii)
        z=normalize(fast(x,st),st)
        v=trace_scores(z,w)
        v['hough_ordered']=scores(x,ht)['hough_ordered']
        for j,i in enumerate(ii):
            pred[str(i)]={k:point(a[j]) for k,a in v.items() if not k.startswith('parent')}|{'fixed':w['fixed'].tolist()+[0,0]}
    save('round2/reference',pred)
if __name__=='__main__':main()
