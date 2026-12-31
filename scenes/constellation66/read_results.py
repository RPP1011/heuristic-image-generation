from plan import read,save
from report import interval
import numpy as np

def compare():
    k=sorted(read('focus_read_hashes')['reading'])
    boxes={**read('focus_boxes'),**read('focus_read_boxes')}
    scores={(q['method'],q['key']):q for q in read('focus_scores')+read('focus_read_scores')}
    out={};metrics={}
    edited=np.array([q['edited'] for q in read('reading_audit')]).repeat(2)
    for m in ('guard','reading','reference'):
        n=np.array([sum(v[0]>=.5 for v in boxes[m+'/'+i].values()) for i in k])
        hit=np.array([int(scores[m,i]['rank']==1) for i in k])
        v=metrics[m]=dict(all3=(n==3).astype(int),objects=n,hit=hit)
        out[m]={name:[int(x.sum()),int(x[edited].sum())] for name,x in v.items()}
    out['reading_minus_guard']={f:interval(x-metrics['guard'][f],np.arange(len(k))//2) for f,x in metrics['reading'].items()}
    save('read_results',out)
    print(out)
if __name__=='__main__':compare()
