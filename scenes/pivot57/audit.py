"""Measure direct reuse of COCO geometry and non-inpainted photo neighborhoods."""
from surround import *
from acquire import filename
def transferred(pic,ref,m):
    # Offset-invariant per-channel neighborhood RMS, 8x8 tiles in the 160px source frame.
    def tiles(x):return x.reshape(20,8,20,8,-1)
    d=tiles(pic.astype('f')-ref.astype('f'))
    rms=np.sqrt(np.mean((d-d.mean((1,3),keepdims=True))**2,(1,3,4)))
    contrast=np.sqrt(np.mean(np.var(tiles(ref.astype('f')),axis=(1,3)),axis=2))
    return (rms<7.)&(contrast>=10.)&(tiles(m).max((1,3,4))==0)
def main():
    places=Places()
    bank={v['image']:v['sha256'] for v in read('sources')}
    H=read('fresh_hashes')
    data=read('fresh_context')
    stats={};methods=['straight','stencil','pivot','context','wash','reference']
    for k,s in data.items():
        c=s['context']
        targets=[]
        for j,i in enumerate(c['images']):
            f=filename(i)
            assert sha(f.read_bytes())==bank[i]
            a=resize(cv.imread(str(f),cv.IMREAD_COLOR|cv.IMREAD_IGNORE_ORIENTATION),160)
            m=places.load(i)[1]
            if j and c['flip']:a=a[:,::-1];m=m[:,::-1]
            targets.append((a,m))
        values={}
        for method in methods:
            raw=Path('fresh',method,k+'.png').read_bytes()
            assert sha(raw)==H[method][k][0]
            pic=resize(cv.imdecode(np.frombuffer(raw,np.uint8),cv.IMREAD_COLOR),160)
            hits=[transferred(pic,a,m) for a,m in targets]
            values[method]=int((hits[0]|hits[1]).sum())
        stats[k]=values
    means={m:float(np.mean([v[m]/400 for v in stats.values()])) for m in methods}
    print(means)
    reuse={}
    for g in ('focus','natural','fresh'):
        a=[row for row in read(g+'_pivot').values() if row['active']]
        pairs=[tuple(v['geometry'] for v in row['layers']) for row in a]
        instances=[tuple(v[k] for v,k in zip(row['layers'],['person','object'])) for row in a]
        reuse[g]=dict(active=len(a),shared_geometry=sum(i==j for i,j in pairs),distinct_templates=len(set(instances)),
                      distinct_textures=len(set((r['layers'][0]['source'],*r['layers'][1]['images']) for r in a)))
    print(reuse)
    save('audit',dict(means=means,counts=stats,templates=reuse))
    print('AUDITED')
if __name__=='__main__':main()
