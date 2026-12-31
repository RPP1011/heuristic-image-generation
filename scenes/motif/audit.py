"""Compare known source content using actual masks, centered object tones and whole-scene blocks."""
from press import *
from plan import read,save,sha
from fit import texture,aligned
from weave import guide,image,zoom
from concurrent.futures import ThreadPoolExecutor
@lru_cache(2048)
def exemplar(i):
    m,x=texture(LOOKUP[i])
    return m>0,gray(x).astype('f')
def align(data,m):
    y,x=np.where(m)
    sl=np.s_[y.min():y.max()+1,x.min():x.max()+1]
    return cv.resize(data[sl].astype('f'),(80,80),interpolation=cv.INTER_AREA)
@lru_cache(256)
def cohort(name,mode):
    r=DB['classes'][name][mode]
    group=next(g for g in GROUPS[name] if r['ids'][0] in [z['id'] for z in g['rows']])
    ids=list(dict.fromkeys([z['id'] for z in group['rows'][:36]]+r['ids']))
    masks=[]
    for i in ids:
        m=aligned(LOOKUP[i])
        z=align(m,m)>.5
        masks.extend([z,z[:,::-1]])
    return ids,np.array(masks)
def audit_layer(p):
    group=DB['classes'][p['kind']][p['view']]
    ids,masks=cohort(p['kind'],p['view'])
    result=dict(name=p['kind'],photo=p['source'],annotation=p['annotation'],n=len(ids),
        contributors=[LOOKUP[i]['image_id'] for i in group['ids']],maximum=max(p['weights']))
    assert min(p['weights'])>=0 and max(p['weights'])<=.400001 and abs(sum(p['weights'])-1)<.00001
    for mode in ['motif','press','rigid']:
        data,alpha=draw_object(DB,p,(49,45,30),'motif') if mode=='motif' else draw_plate(DB,ARCHIVE,p,(49,45,30),mode)
        m=alpha>.5
        z=align(m,m)>.5
        g=align(gray(data),m)
        scores=np.sum(masks&z,(1,2))/np.sum(masks|z,(1,2))
        source=ids[int(np.argmax(scores))//2]
        corr=[]
        for i in group['ids']:
            old,raw=exemplar(i)
            s=align(old,old)>.5
            r=align(raw,old)
            for u,v in [(s,r),(s[:,::-1],r[:,::-1])]:
                valid=u&z
                if valid.sum()<40:continue
                a=g[valid];b=v[valid]
                a=a-a.mean();b=b-b.mean()
                c=float((a@b)/(np.linalg.norm(a)*np.linalg.norm(b)+1.e-5))
                corr.append((c,i))
        result[mode]=dict(iou=round(float(max(scores)),5),source=source,corr=round(max(corr,default=(0,None))[0],5))
    return result
def audit_blocks(k):
    ids=traces[k]['ids']
    seed=programs[k]['seed']
    banks=[]
    for i in ids:
        src=image(i)
        banks.append([gray(v)/255. for v in [zoom(src,128),guide(src,128,seed),zoom(guide(src,256,seed),128)]])
    out={}
    for m in ['cut','reference','motif','press']:
        raw=Path('fresh',m,k+'.png').read_bytes()
        assert sha(raw)==H[m][k][0]
        y=gray(zoom(cv.imdecode(np.frombuffer(raw,np.uint8),cv.IMREAD_COLOR).astype('f'),128))/255.
        flags=[np.logical_or.reduce([((x-y)**2).reshape(16,8,16,8).mean((1,3))<.05**2 for x in bank]) for bank in banks]
        out[m]=dict(union=int(np.logical_or.reduce(flags).sum()),best=max(int(f.sum()) for f in flags))
    return k,out
def run():
    global GROUPS,LOOKUP,DB,ARCHIVE,traces,programs,H
    DB=model();ARCHIVE=get_db()
    GROUPS=read('groups')
    LOOKUP={z['id']:z for arr in GROUPS.values() for part in arr for z in part['rows']}
    traces=read('cut_trace');programs=read('programs')
    H={**read('fresh_hashes'),'press':read('press_hashes')}
    layers={}
    for k,p in programs.items():
        q=outline_program(ARCHIVE,p)
        layers[k]=[audit_layer(l) for l in q['layers']]
    save('components',layers)
    print('checked',sum(map(len,layers.values())))
    with ThreadPoolExecutor(3) as pool:save('blocks',dict(pool.map(audit_blocks,sorted(traces))))
    print('VERIFIED')
if __name__=='__main__':run()
