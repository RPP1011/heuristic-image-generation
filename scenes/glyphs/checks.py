"""Offline checks for source separation, class recognition, and pattern support."""
import base64,gzip,json
import numpy as np
from pathlib import Path
from build import packed
from analyze import ci
def main():
    folds=json.loads(Path('folds.json').read_text())
    db=json.loads(gzip.decompress(b''.join(p.read_bytes() for p in sorted(Path('checkpoint').glob('*.chunk')))))
    with packed('../views/checkpoint') as f:
        original=json.load(f.extractfile('views.json'))
        credit=json.load(f.extractfile('credits.json'))
    used={}
    for name,g in original['catalog'].items():
        for r in g['contrast']:
            for m in original['materials'][r['key']]['matches']:
                used.setdefault(m['source'],set()).add(name)
    support=[]
    for k,book in enumerate(db['book']):
        f=folds[k]
        assert not set(f['training'])&set(f['target'])
        assert not set(f['photos'])&set(f['target_photos'])
        assert set(f['photos'])=={credit[s]['image_id'] for s in book['sources']}
        assert set(f['training'])=={n for s in book['sources'] for n in used[s]}
        assert len(base64.b64decode(book['atoms']))==book['n']*64
        assert min(book['classes'])>=4
        tags=[set() for _ in range(book['n'])]
        photos=set()
        for name in f['target']:
            for r in original['catalog'][name]['contrast']:
                for m in original['materials'][r['key']]['matches']:photos.add(credit[m['source']]['image_id'])
                data=db['programs'][r['key']]
                assert data['book']==k
                seq=np.frombuffer(base64.b64decode(data['stream']),dtype=np.uint8).reshape(-1,3)
                assert len(seq)==9**2+17**2+33**2
                assert seq[:,[0,2]].max()<book['n']
                for label in np.unique(seq[seq[:,1]>0,0]):tags[label].add(name)
        assert photos==set(f['target_photos'])
        support.append(dict(atoms=book['n'],training_min=min(book['classes']),
                  target_class_median=float(np.median(list(map(len,tags)))),
                  used_by_10_or_more=sum(len(t)>=10 for t in tags)))
    scores=json.loads(gzip.decompress(Path('isolated_scores.json.gz').read_bytes()))
    with packed('extension') as f:
        scores+=json.loads(gzip.decompress(f.extractfile('isolated_scores.json.gz').read()))
    out={'support':support};hits={}
    for m in ('photo','tone','shuffle','vote','sample','primary'):
        subset=sorted((r for r in scores if r['method']==m),key=lambda r:(r['name'],r['view']))
        assert [(r['name'],r['view']) for r in subset]==[(n,j) for n in sorted(original['catalog']) for j in range(3)]
        hits[m]=np.array([int(r['rank']==1) for r in subset]).reshape(79,3)
        out[m]=dict(top1=int(hits[m].sum()),top5=sum(r['rank']<=5 for r in subset))
    for a,b in [('vote','tone'),('vote','shuffle'),('sample','vote'),('sample','photo'),('primary','vote'),('primary','photo')]:
        out[a+'-'+b]=ci((hits[a]-hits[b]).mean(1))
    Path('objects.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out)
if __name__=='__main__':main()
