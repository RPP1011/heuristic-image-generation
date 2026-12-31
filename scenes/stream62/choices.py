"""Inspect source selection with the drawing logs alone."""
from report import read
from pathlib import Path
import json

def choices(m):
    a=read('fresh_'+m)
    f=read('focus_'+m)
    def sequence(row):return [l['donors'][1] for l in row['layers']]
    items=[(a[k],a[k[:3]+'1']) for k in a if k.endswith('-0') and a[k]['layers']]
    anchors=0
    for k,row in f.items():
        if int(k[:2])%2:continue
        other=f[f'{int(k[:2])+1:02d}'+k[2:]]
        anchors+=int(row['layers'][1]['donors']!=other['layers'][1]['donors'])
    return dict(nonempty=len(items),repeated=sum(sequence(a)==sequence(b) for a,b in items),
                right_pair_changed=anchors)

if __name__=='__main__':
    out={m:choices(m) for m in ['donor','quality','selected','guided']}
    a,b=(read('fresh_hashes')[m] for m in ['quality','selected'])
    out['caption_changes']=sum(a[k]!=b[k] for k in a)
    print(out)
    Path('choices.json').write_text(json.dumps(out,indent=2)+'\n')