"""Render the caption variant on the same person-focused prompts only."""
from render import *
from concurrent.futures import ProcessPoolExecutor

def worker(w):
    hashes,trace={},{}
    previous=read('focus_trace.json')['tailor']
    with browser('costume') as page:
        for r in read('focus.json')[w::3]:
            i=r['index']
            for j,seed in enumerate(r['seeds']):
                k=f'{i:02d}-{j}'
                png,p,_=draw(page,r['text'],seed,'words')
                actors=p['plan']['tailor']['people']
                assert [r['pose'] for r in actors]==[r['pose'] for r in previous[k]]
                trace[k]=[{key:a[key] for key in ['id','pose','matches','bonus','after','before','folded','total','cropped']} for a in actors]
                if [a['id'] for a in actors]==[v['id'] for v in previous[k]]:
                    assert sha(png)==read('focus_hashes.json')['tailor'][k][0]
                hashes[k]=[sha(png),len(actors)]
                Path('words/words',k+'.png').write_bytes(png)
            if i%12==0:print('words',i,flush=True)
    return hashes,trace
if __name__=='__main__':
    Path('words/words').mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(3) as pool:result=list(pool.map(worker,range(3)))
    for name,part in zip(['hashes','trace'],zip(*result)):
        data={k:v for items in part for k,v in items.items()}
        assert len(data)==192
        write('words_'+name+'.json',{'words':data})
    print('COMPLETE')
