"""Secondary check on saved 8-bit outputs including a clean Gaussian control."""
from evaluate import describe,SVC
from scipy.stats import binomtest
from denoise import *
import json

def audit(kind):
    d=np.load(kind+'.npz');train=~d['test']
    clf=SVC(C=10,kernel='rbf',gamma='scale').fit(describe(d['x'][train].astype('f')/255),d['y'][train])
    m=load(kind); y=np.load(kind+'/local.npz')['y']
    rng=np.random.default_rng(80650391)
    x=initial(m,y,80650391)
    rng.standard_normal((len(y),24),dtype='f')
    clean=(x-SIGMAS[0]*rng.standard_normal(x.shape,dtype='f')).clip(0,1)
    data={'gaussian':np.uint8(np.rint(clean*255))}
    data.update({mode:np.load(kind+'/'+mode+'.npz')['x'] for mode in MODES})
    hit={k:clf.predict(describe(v.astype('f')/255))==y for k,v in data.items()}
    result={}
    for k in hit:
        a,b=hit[k],hit['attention']
        win=int((b&~a).sum());loss=int((a&~b).sum())
        result[k]={'n':len(y),'correct':int(a.sum()),'attention_wins':win,'attention_losses':loss,
          'paired_p':binomtest(win,win+loss).pvalue if win+loss else 1.0,
          'mean_abs_change_to_attention':float(abs(data[k].astype('f')-data['attention']).mean())}
    print(kind,result)
    Path(kind+'/audit.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':audit(sys.argv[1])
