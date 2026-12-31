"""Pre-pose structural source dependence. No claim about RGB or downstream originality."""
from fit import *
def unpack(s):
    return [np.frombuffer(base64.b64decode(p),np.uint8) for p in s['paths']]
def stats(f,ids,ref):
    p=shares(f,ids)
    mask=f>0
    corr=np.corrcoef(np.vstack([f[None],ref]).reshape(1+len(ref),-1))[0,1:].max()
    # Every possible same-position window. Restrict to majority foreground.
    def windows(m):
        z=cv2.integral(m.astype(np.uint8))
        return z[8:,8:]+z[:-8,:-8]-z[8:,:-8]-z[:-8,8:]
    keep=windows(mask)>=32
    copied=np.stack([windows(f!=u)==0 for u in ref]).any(0)
    assert keep.any()
    iou=((mask&(ref>0)).sum((1,2))/(mask|(ref>0)).sum((1,2))).max()
    # Aggregate rank jumps over 4-connected cut edges where either side is visible.
    jumps=[]
    for a,b in [(f,ids),(f.T,ids.T)]:
        crossing=(b[:,1:]!=b[:,:-1])&((a[:,1:]>0)|(a[:,:-1]>0))
        jumps.extend(np.abs(np.diff(a.astype(float),axis=1)[crossing]))
    return dict(dominant=p.max(),weakest=p[np.unique(ids)].min(),corr=corr,iou=iou,
                copied=copied[keep].mean(),detached=fragmentation(f),
                jump=np.mean(jumps) if jumps else None)
def summarize(rows):
    def avg(k):
        vals=[r[k] for r in rows if r[k]!=None]
        return round(float(np.mean(vals)),6) if vals else None
    return dict(n=len(rows),**{k:avg(k) for k in rows[0]},max_share=round(float(max(r['dominant'] for r in rows)),6),
                min_share=round(float(min(r['weakest'] for r in rows)),6))
def main():
    cfg=json.loads(gzip.decompress(Path('cuts.json.gz').read_bytes()))
    occ=json.loads(Path('trace.json').read_text())
    src=json.loads(Path('../fusion/sources.json').read_text())
    names=['chroma','straight','splice','triple']
    results={k:{} for k in names}
    err=[]
    for name,views in ranks().items():
        allfields=np.concatenate([decode(v) for v in views])
        refs=np.concatenate([allfields,allfields[:,:,::-1]])
        for v,view in enumerate(views):
            fields=decode(view)
            assert len({x['image'] for x in src[name][v]['sources']})==3
            for i,a in enumerate(fields):
                key=(name,v,i)
                results['chroma'][key]=stats(a,np.full_like(a,i),refs)
                specs=cfg[name][v][i]
                for k,s in specs.items():
                    paths=unpack(s)
                    assert all(np.all(np.abs(np.diff(p.astype(float)))<=1) for p in paths)
                    if len(paths)>1:assert (paths[0]<paths[1]).all()
                    f,ids=join(fields,s['order'],s['axis'],paths)
                    assert np.allclose(s['share'],shares(f,ids),atol=1e-6)
                    results[k][key]=stats(f,ids,refs)
                r,l=specs['splice'],specs['straight']
                assert r['axis']==l['axis'] and r['order']==l['order']
                err.append(abs(r['share'][i]-l['share'][i]))
    out=dict(share_error=[float(np.mean(err)),max(err)])
    for m,rows in results.items():
        assert len(rows)==336
        out[m]=dict(bank=summarize(list(rows.values())),
                    occurrences=summarize([rows[tuple(x)] for objects in occ.values() for x in objects]))
    raw=json.dumps(out,indent=2)+'\n'
    Path('audit.json').write_text(raw)
    print(raw)
if __name__=='__main__':main()
