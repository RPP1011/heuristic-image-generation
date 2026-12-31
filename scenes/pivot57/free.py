"""Follow-up. Borrow Straight's donor choice independently of the pose observation."""
import pivot
from pivot import prepare,build,surface,solve
def program(db,atlas,W,text,seed,method,places=None):
    if method!='free':return pivot.program(db,atlas,W,text,seed,method,places)
    p=build(db,atlas,W,text,seed,'stencil')
    p['engine']='free'
    if not p['active']:return p,None
    actor,q=p['layers']
    sources=prepare(db,atlas,text,seed)
    proposal=next((r for r in sources['layers'] if r['kind']==q['kind']),None)
    blocked={q['geometry'],actor['geometry'],actor['source']}
    p['borrowed']=bool(proposal and blocked.isdisjoint(proposal['images']))
    if p['borrowed']:
        for key in ('view','images','donors','reflect','slot','share'):
            q[key]=proposal[key]
        q['flip_surface']=bool(proposal['mirror'])!=p['flip']
    pic=surface(atlas,q)
    solve(W,p,pic[1])
    return p,pic
