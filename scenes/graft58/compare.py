"""Compare the follow-up with Named's original selection on the same controlled prompts."""
from report import interval,read
from pathlib import Path
import json,numpy as np
def main():
    items=read('focus')
    keys=[f'{i:02d}-{j}' for i in range(len(items)) for j in range(2)]
    out={};raw={}
    pair=np.arange(len(keys))//8
    for m,root in [('named',''),('local','control/')]:
        h=read(root+'focus_hashes')[m]
        b=read(root+'binding')
        runs=read('focus_'+m)
        scores=[r for r in read(root+'focus_scores') if r['method']==m]
        assert [r['key'] for r in scores]==sorted(h)==keys
        assert all(runs[k]['seed']==items[int(k[:2])]['seeds'][int(k[-1])] and h[k][0]==runs[k]['sha'] for k in keys)
        all_terms=[b[m+'/'+k] for k in keys]
        ret=raw[m]={}
        ret['hit']=np.array([r['rank']==1 for r in scores],float)
        ret['both']=np.array([r['left']['rank']==1 and r['right']['anchor']==1 for r in all_terms],float)
        count={}
        for task,s in [('color',1),('noun',2)]:
            changed=[];left=[];right=[]
            for k,v in zip(keys,all_terms):
                if task not in v:continue
                i=int(k[:2]);other=f'{i^s:02d}-'+k[-1]
                a=runs[k]['layers'];d=runs[other]['layers']
                assert len(a)==len(d)==2
                changed.append(a[1]!=d[1])
                left.append(v[task]['left']);right.append(v[task]['right'])
            count[task]=dict(edits=len(left),different_neighbor=sum(changed),
                     median_left=float(np.median(left)),median_right=float(np.median(right)),
                     over_one_percent_right=int(sum(x>=.01 for x in right)))
            ret[task+'_local']=np.repeat([float(x>=.03 and y<.01) for x,y in zip(left,right)],len(keys)//len(left))
        out[m]=dict(controls=count,hits=int(ret['hit'].sum()),both=int(ret['both'].sum()),
                    median_ms=float(np.median([r['ms'] for r in runs.values()])))
    out['local_minus_named']={key:interval(v-raw['named'][key],pair) for key,v in raw['local'].items()}
    Path('comparison.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out)
if __name__=='__main__':main()
