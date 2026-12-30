import numpy as np,json
from core import names
goal=.6*np.r_[np.eye(12),-np.eye(12)]
def analysis(filename):
 q=np.load(filename)['delta']
 stats=[]
 for method,arr in zip(['Best PC','Rotation','Linear inverse','Adaptive','Second pass'],q.transpose(1,0,2,3)):
    e=abs(arr[:,:,:12]-goal)
    ok=e.max(-1)<=.15
    drift=abs(arr[:,:,12:]).max(-1)
    stats.append(dict(method=method,count=ok.size,passed=int(ok.sum()),rate=float(ok.mean()),
      by_feature=dict(zip(names,ok.reshape(-1,12).mean(0).tolist())),
      audit_max_median=float(np.median(drift)),audit_passed=int((ok&(drift<=.15)).sum()),
      audit_drift_over_015_given_success=float((drift[ok]>.15).mean()) if ok.any() else None,
      median_max_miss=float(np.median(e.max(-1))),p90_max_miss=float(np.quantile(e.max(-1),.9))))
    print(method,ok.sum(),ok.size,round(ok.mean()*100,3),round(np.median(drift),3),stats[-1]['audit_passed'])
 print(stats[-1])
 return stats
if __name__=='__main__':
 json.dump({f:analysis(f) for f in ['results.npz','refresh.npz']},open('scores.json','w'),indent=2)
