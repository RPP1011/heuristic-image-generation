"""Render the exact two selected source photographs using the earlier cutout pipeline."""
from pathlib import Path
import json
from learn import Generator, cv


def main():
    bank=Generator()
    lines=Path('ge.jsonl').read_text().splitlines()
    rows=[]
    for r in json.loads(Path('pairs_draws.json').read_text()):
        if r['label']!='intact':
            continue
        p=r['program'][0]
        source=p['ids'][0]
        assert bank.records[source]['name']==p['name']
        bank.groups[p['name']]=[source]
        i,j=r['i'],r['idx']
        image,trace=bank.render(json.loads(lines[i])['prompt'],r['seed'],control=True)
        assert trace[0]['sources']==[source]
        dest=Path('runs/original')/f'{i:05d}'
        (dest/'samples').mkdir(exist_ok=True,parents=True)
        (dest/'metadata.jsonl').write_text(lines[i]+'\n')
        assert cv.imwrite(str(dest/'samples'/f'{j:05d}.png'),image)
        rows.append(dict(i=i,idx=j,seed=r['seed'],trace=trace))
    assert len(rows)==160
    Path('original_draws.json').write_text(json.dumps(rows)+'\n')


if __name__=='__main__':
    main()
