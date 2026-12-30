from core import *
import sys
data=np.load(sys.argv[1] if len(sys.argv)>1 else 'results.npz')
q=data['delta']
print(q.shape)
summary={}
def stats(a):
 target=(a*np.r_[np.eye(12),-np.eye(12)]).sum(-1)
 off=a*(1-np.vstack([np.eye(12)]*2))
 maxoff=np.max(abs(off),axis=-1)
 ok=(abs(target-.6)<=.15)&(maxoff<=.15)
 fraction=target**2/np.maximum(1e-14,(a*a).sum(-1))
 def row(x):return [np.mean(z) for z in x]
 v=dict(success=ok.mean(),median_target=np.median(target),median_share=np.median(fraction),
    median_max_other=np.median(maxoff),p90_max_other=np.quantile(maxoff,.9),
    rms_other=np.sqrt((off**2).sum(-1).mean()/11),
    mae=np.mean(abs(target-.6)),direction=(target>0).mean())
 return v
for m,key in enumerate(['pca','rotation','linear','adaptive']):
 a=q[:,m,:,:12];s=stats(a); summary[key]=s
 s['median_max_audit']=np.median(abs(q[:,m,:,12:]).max(-1))
 s['median_edit_length']=np.median(data['moves'][:,m])
 print(key,' '.join(f'{k}={v:.4f}' for k,v in s.items()))
summary['traits']={}
for i,name in enumerate(names):
 a=q[:,3,:,:12]
 b=a[:,[i,i+12]].reshape(-1,12)
 ok=(abs(b[:,i]*np.tile([1,-1],len(a))-.6)<=.15)&(np.delete(abs(b),i,axis=1).max(-1)<=.15)
 print(name,round(ok.mean(),4));summary['traits'][name]=ok.mean()
r=data['residual']
print('Residual leakage',np.median(abs(r[:,:12]).max(-1)),len(r))
summary['residual_max_median']=np.median(abs(r[:,:12]).max(-1))
if len(q)==792:Path('summary.json').write_text(json.dumps(summary,indent=2))
