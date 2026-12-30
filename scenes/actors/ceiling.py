"""Evaluation only. Hindsight upper bounds for this exact finite candidate set."""
from build import packed
import json
from pathlib import Path

def main():
    with packed('archive') as data:
        scores={(x['method'],x['key']):x for x in json.load(data.extractfile('scores.json'))}
        hashes={k:v for v,k in (r.decode().split() for r in data.extractfile('hashes.txt'))}
        det=json.load(data.extractfile('detections.json'))
    prompts=json.loads(Path('prompts.json').read_text())
    arms=['joint','scale','pose','coupled','material','actors','context']
    out={}
    for group,span in [('interactions',range(64)),('random',range(64,80)),('open',range(80,96)),('all',range(96))]:
        keys=[f'{p:02d}-{s}' for p in span for s in [0,1]]
        def hit(m,k):return scores[m,k]['rank']==1
        def aligned(m,k):
            p=prompts[int(k[:2])]
            a,b=[det[m+'/'+k].get(p[label],[0]*5) for label in ('subject','surface')]
            return (min(a[0],b[0])>=.5 and min(a[3],b[3])>max(a[1],b[1]) and
                    min(a[4],b[4])>max(a[2],b[2]) and (p['group']=='handheld' or a[2]+a[4]<b[2]+b[4]))
        table=out[group]={'draws':len(keys),'prompts':len(span)}
        for name,methods in [('old',arms[:1]),('geometry',arms[:4]),('initial',arms[:6]),
                             ('all_seven',arms),('reference',['reference'])]:
            def any_match(k):return any(hit(m,k) for m in methods)
            row=table[name]=dict(top1=sum(map(any_match,keys)),
                prompts_with_a_hit=sum(any(any_match(f'{p:02d}-{s}') for s in [0,1]) for p in span),
                unique_images=sum(len({hashes[f'{m}/{k}.png'] for m in methods}) for k in keys))
            if group=='interactions':
                row['aligned']=sum(any(aligned(m,k) for m in methods) for k in keys)
                row['simultaneous']=sum(any(aligned(m,k) and hit(m,k) for m in methods) for k in keys)
    Path('ceiling.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
