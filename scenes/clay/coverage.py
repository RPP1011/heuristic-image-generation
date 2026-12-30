"""Post-generation diagnostic of catalog gaps. No pixels are used."""
from pathlib import Path
import re,json,zipfile
from build import read
# Evaluation-only aliases, deliberately small. Count a mention only if the
# class is also annotated as an object in the corresponding COCO image.
ALIASES={
    'person':['people','men','man','woman','women','child','children','boy','girl','player','runner','passenger'],
    'bicycle':['bike'],'car':['automobile'],'motorcycle':['motorbike'],
    'boat':['ship','sailboat'],'tv':['television'],'couch':['sofa'],'cell phone':['phone'],
    'refrigerator':['fridge'],'sports ball':['ball'],'potted plant':['house plant'],
    'airplane':['plane','jet'],'teddy bear':['teddy-bear']
}
def norm(t):return ' '.join(re.findall('[a-z]+',t.lower()))
def mentioned(text,name):
    return any(re.search(r'\b'+w+r'(?:es|s)?\b',norm(text)) for w in [name]+ALIASES.get(name,[]))
def main():
    root=Path('external')
    prompts=json.loads((root/'prompts.json').read_text())
    drawn={}
    for r in map(json.loads,(root/'clay.jsonl').read_text().splitlines()):
        drawn[r['key']]=[o['name'] for o in r['program']['objects']]
    with zipfile.ZipFile('anno.zip') as z:
        db=json.load(z.open('annotations/instances_val2017.json'))
    labels={c['id']:c['name'] for c in db['categories']}
    actual={p['image']:set() for p in prompts}
    for a in db['annotations']:
        if a['image_id'] in actual and not a['iscrowd']:
            actual[a['image_id']].add(labels[a['category_id']])
    names=set(read('base')['programs'])|set(read('extra'))
    rows=[];missing={}
    for p in prompts:
        k=p['index']
        expected=sorted(c for c in actual[p['image']] if mentioned(p['text'],c))
        planned=drawn[f'{k:02d}-0']
        assert drawn[f'{k:02d}-1']==planned
        def hits(source):
            return [c for c in expected if set([c]+ALIASES.get(c,[])).intersection(source)]
        available=hits(names)
        for c in set(expected)-set(available):missing[c]=missing.get(c,0)+1
        rows.append(dict(index=k,expected=expected,available=available,planned=planned,matched=hits(planned)))
    counts={k:sum(len(r[k]) for r in rows) for k in ('expected','available','matched')}
    counts.update(evaluable=sum(bool(r['expected']) for r in rows),
                  all_matched=sum(bool(r['expected']) and r['expected']==r['matched'] for r in rows),
                  missing=dict(sorted(missing.items())))
    (root/'coverage.json').write_text(json.dumps(dict(counts=counts,rows=rows),indent=2)+'\n')
    print(counts)
if __name__=='__main__':main()
