"""Additional exploratory render on the fixed focus and natural prompts."""
from render import *
from concurrent.futures import ProcessPoolExecutor
import shutil
def worker(w):
    result={}
    with browser('prototype') as page:
        for group in ['focus','natural']:
            H={};T={}
            for p in read(group+'.json')[w::3]:
                for j,s in enumerate(p['seeds']):
                    k=f"{p['index']:02d}-{j}"
                    png,r,_=draw(page,p['text'],s,'prototype')
                    q=r['plan']['tandem']
                    H[k]=[sha(png),int(q['active'])]
                    Path('extra',group,'prototype',k+'.png').write_bytes(png)
                    actors=r['plan']['tailor']['people']
                    T[k]=dict(active=q['active'],cluster=q.get('frequency'),pose=[a['pose'] for a in actors],
                         source=q.get('source'),actor=[a['credit']['image_id'] for a in actors],photo=q.get('photo'))
                    if q['active']:
                        assert q['photo']==r['plan']['objects'][0]['ordinal']['source']
                        assert len(set([q['source'],q['photo'],T[k]['actor'][0]]))==3
                        assert q['person'] not in [q['photo'],T[k]['actor'][0]]
                if p['index']%12==0:print(group,p['index'],flush=True)
            result[group]=H,T
    return result
def main():
    for g in ['focus','natural']:
        Path('extra',g,'prototype').mkdir(parents=True,exist_ok=True)
        shutil.copyfile(g+'.json','extra/'+g+'.json')
    with ProcessPoolExecutor(3) as pool:result=list(pool.map(worker,range(3)))
    for g in ['focus','natural']:
        for i,what in enumerate(['hashes','trace']):
            data={k:v for p in result for k,v in p[g][i].items()}
            assert len(data)==2*len(read(g+'.json'))
            write('extra/'+g+'_'+what+'.json',{'prototype':data})
    print('CPU DONE')
if __name__=='__main__':main()
