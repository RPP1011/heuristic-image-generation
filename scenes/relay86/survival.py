"""Which subject disappears from the external detectors when layers are moved?"""
from plan import read, save
from manifest import METHODS

def report():
    out={}
    for group,scope in [('focus','actions'),('focus','controls'),('natural','previous'),('natural','new')]:
        contacts=read(group+'_contact')
        ps=read(group)
        idx=0 if scope in ('actions','previous') else 1
        keys=[f'{i:02d}-{s}' for i in range(len(ps)) if (i%2 if group=='focus' else i//16)==idx for s in [0,1]]
        r=out[scope]=dict(n=len(keys))
        def events(m):
            rows=[contacts[m+'/'+k] for k in keys]
            return {'person':{k for k,x in zip(keys,rows) if x['person']>=.5},
                'object':{k for k,x in zip(keys,rows) if x['prop']>=.5},
                'both':{k for k,x in zip(keys,rows) if 'gap' in x},
                'near':{k for k,x in zip(keys,rows) if x.get('gap',1)<.095},
                'wrist_or_ankle':{k for k,x in zip(keys,rows) if x.get('extremity',1)<.095}}
        sets={m:events(m) for m in METHODS}
        for m,u in sets.items():r[m]={k:len(v) for k,v in u.items()}
        for a,b in [('folio','relay'),('folio','pose'),('pose','paired'),('paired','aligned'),('aligned','relay')]:
            paired=r[a+'_to_'+b]={}
            for name,s in sets[a].items():
                t=sets[b][name]
                paired[name]=dict(lost=sorted(s-t),gained=sorted(t-s))
    save('survival',out)
    print(out['actions']['folio'],out['actions']['relay'])
if __name__=='__main__':report()
