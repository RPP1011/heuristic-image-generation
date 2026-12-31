"""Repeat the previous retrieval-based Cut renderer on the same prompts and machine."""
from cut import *
from time import perf_counter
import resource
def main():
    H={};T={};D={}
    pool={r['image'] for r in read('credits')}
    ranker=Index(read('bank'))
    database()
    out=Path('fresh/cut')
    out.mkdir(parents=True,exist_ok=True)
    fixed=read('picks')
    for p in read('holdout'):
        i=p['index']
        for j,seed in enumerate(p['seeds']):
            k=f'{i:02d}-{j}'
            start=perf_counter()
            eligible=[r for r in ranker.rank(p['text']) if r['image'] in pool][:5]
            if len(eligible)<3:
                fallback=[i for i in sorted(ranker.rows,key=lambda i:sha(str(i).encode()))[:40] if i in pool and i not in {r['image'] for r in eligible}]
                eligible.extend(dict(image=t,score=0,matches=[]) for t in fallback[:3-len(eligible)])
            assert eligible==fixed[i]['phrase'],(eligible,fixed[i]['phrase'])
            ids=[r['image'] for r in choose(eligible,seed)]
            img,levels=cut(ids,seed,p['text'])
            data=encode(img)
            (out/(k+'.png')).write_bytes(data)
            T[k]=[round((perf_counter()-start)*1000,3),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,0]
            H[k]=[sha(data),0]
            D[k]=dict(ids=ids,levels=levels)
        if i%10==0:print('cut',i,T[k][0],flush=True)
    save('cut_hashes',H);save('cut_time',T);save('cut_trace',D)
    print('COMPLETE cut')
if __name__=='__main__':main()
