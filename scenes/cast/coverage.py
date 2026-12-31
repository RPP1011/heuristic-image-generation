"""Post-hoc diagnostic on archived results, never called by the renderer."""
from collections import Counter
from report import read
import json
from pathlib import Path

def main():
    targets=read('fresh_targets')
    presence=read('fresh_presence')
    groups=read('model')['groups']
    layers=read('fresh_trace')['cast']
    parts={}
    labels=Counter()
    for i,row in targets.items():
        for name in row['wanted'].values():
            labels[name]+=1
            for j in [0,1]:
                key=f'{i}-{j}'
                if name=='person':g='person'
                elif name not in groups:g='outside_other'
                elif any(r[0]==name for r in layers[key]):g='photo'
                else:g='missing_layer'
                part=parts.setdefault(g,Counter())
                part['n']+=1
                for m in ['perch','cast','reference']:
                    part[m]+=int(presence[m+'/'+key][name]>=.5)
    assert sum(v['n'] for v in parts.values())==2*sum(labels.values())
    # How often could choosing among the four actual heuristic outputs at fixed
    # prompt and seed have helped? Uses ground truth after rendering.
    rows=read('focus')
    boxes=read('focus_boxes')
    scores=read('focus_scores')
    rank={(s['method'],s['key']):s['rank'] for s in scores}
    modes=['perch','quality','best','cast']
    possible=Counter()
    for p in rows:
        for j in [0,1]:
            k=f"{p['index']:02d}-{j}"
            possible['n']+=1
            hits=[boxes[m+'/'+k][p['target']][0]>=.5 for m in modes]
            matches=[rank[m,k]==1 for m in modes]
            possible['any_detection']+=any(hits)
            possible['all_detected']+=all(hits)
            possible['any_match']+=any(matches)
            possible['all_matched']+=all(matches)
            possible['any_joint']+=any(h and r for h,r in zip(hits,matches))
    out=dict(broad=parts,broad_prompts_per_label=dict(labels.most_common()),focus=possible)
    print(out)
    Path('coverage.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
