from plan import *
names=['motif','mean','flat','continuous','shape','surface','cut','reference']
def main():
    H={m:read(m+'_hashes') for m in names[:-1]}
    T={m:read(m+'_time') for m in names[:-1]}
    H['reference']={};T['reference']={}
    prompts=read('holdout')
    ref=[json.loads(x) for x in Path('reference.jsonl').read_text().splitlines()]
    assert len(ref)==192
    for a,r in enumerate(ref):
        i,j=divmod(a,2)
        k=f'{i:02d}-{j}'
        assert r['index']==i and r['seed']==prompts[i]['seeds'][j]
        H['reference'][k]=[r['sha'],0]
        T['reference'][k]=[round(r['seconds']*1000,3),r['rss_kb']*1024,r['peak_gpu']]
    for m in names:
        assert len(H[m])==len(T[m])==192
        for k,h in H[m].items():assert sha(Path('fresh',m,k+'.png').read_bytes())==h[0]
    save('fresh_hashes',H);save('fresh_time',T)
    print('JOINED')
if __name__=='__main__':main()
