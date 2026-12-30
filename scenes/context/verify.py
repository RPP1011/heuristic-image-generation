"""Audit splits and source provenance, and check reproducibility of a non-evaluation image."""
from pathlib import Path
import json
import hashlib
import common
from plan import Planner
from paint import render
from prompts import DEV, rows


def main():
    model = Planner()
    assert rows() == json.loads(Path('prompts.json').read_text())
    jobs = json.loads(Path('plans.json').read_text())
    assert len(jobs)==96
    seen = set()
    for key, job in jobs.items():
        if 'error' in job:
            continue
        ids = job['backgrounds'] + [x['source'] for x in job['foreground']]
        assert len(ids) == len(set(ids))
        assert all(model.records[i]['license'] in (4,5) for i in ids)
        seen.update(model.records[i]['image'] for i in ids)
    for ids in json.loads(Path('dictionary.json').read_text()).values():
        assert seen.isdisjoint(ids)
    p = model.plan(DEV[0],251)
    a,t = render(model.records,p)
    b,_ = render(model.records,p)
    assert (a==b).all() and a.shape==(1024,1024,3)
    assert abs(sum(t['background'])-1) < .0001 and min(t['background'])>.1
    print('Checked',len(jobs),'jobs. Development render',hashlib.sha256(a.tobytes()).hexdigest())


if __name__=='__main__':
    main()
