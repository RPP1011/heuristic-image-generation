"""Check what the human renderer selected. Run from scenes/clay."""
from pathlib import Path
import json,hashlib
def main():
    folder=Path('people')
    poses=json.loads(Path('poses.json').read_text())
    index={p['id']:p for p in poses}
    assert len(index)==len(poses)==2400
    ps=json.loads((folder/'prompts.json').read_text())
    assert not set(index)&{p['image'] for p in ps}
    source={m:{r['key']:r for r in map(json.loads,(folder/(m+'.jsonl')).read_text().splitlines())}
            for m in ['random','words','posed']}
    rows=[]
    for p in ps:
        for j,seed in enumerate(p['seeds']):
            k=f"{p['index']:02d}-{j}"
            random,words,aligned=[source[m][k]['program'] for m in source]
            for plan in [random,words,aligned]:
                assert plan['seed']==seed and plan['text']==p['text']
                if 'selection' in plan:
                    assert plan['objects'][-1]['joints']==index[plan['selection']['trainingImage']]['joints']
            assert [o['name'] for o in words['objects']]==[o['name'] for o in aligned['objects']]
            assert words.get('selection',{}).get('trainingImage')==aligned.get('selection',{}).get('trainingImage')
            rows.append(dict(key=k,random=random.get('selection',{}).get('trainingImage'),
                             trained=aligned.get('selection',{}).get('trainingImage'),
                             tags=aligned.get('selection',{}).get('sourceTags',[]),
                             aligned=aligned.get('selection',{}).get('aligned',[]),
                             objects=[o['name'] for o in aligned['objects']]))
    stats=dict(actors=sum(r['trained'] is not None for r in rows),matched=sum(bool(r['aligned']) for r in rows),
        unique=len({r['trained'] for r in rows if r['trained'] is not None}))
    print(stats)
    (folder/'audit.json').write_text(json.dumps(dict(stats=stats,rows=rows),indent=1)+'\n')
if __name__=='__main__':main()
