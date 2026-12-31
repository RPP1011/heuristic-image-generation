"""Retrospective audit of Perch's planned people before the two new trials."""
from render import *
from collections import Counter
def main():
    rows=read('../cast/holdout.json')
    targets=read('../cast/fresh_targets.json')
    presence=read('../cast/fresh_presence.json')
    hashes=read('../cast/fresh_hashes.json')['perch']
    out={}
    counts=Counter()
    with browser() as page:
        for k,row in targets.items():
            if 'person' not in row['wanted'].values():continue
            for j,seed in enumerate(rows[int(k)]['seeds']):
                key=k+'-'+str(j)
                png,program,_=draw(page,rows[int(k)]['text'],seed,'perch')
                n=len(program['plan']['tailor']['people'])
                score=presence['perch/'+key]['person']
                out[key]=dict(planned=n,confidence=score,identical=sha(png)==hashes[key][0])
                counts[(n,score>=.5)]+=1
    print(counts,'identical hashes',sum(v['identical'] for v in out.values()))
    assert len(out)==40
    write('prior.json',out)
if __name__=='__main__':main()
