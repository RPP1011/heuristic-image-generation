"""Audit selection of structure sources and losses before the relation solver."""
from render import *
from relations import SUPPORT

def measure():
    out={}
    with browser() as page:
        for group,f in [('fresh','holdout'),('natural','natural'),('paired','pairs')]:
            rows=read(f+'.json')
            hashes=read(group+'_hashes.json')
            traces=read(group+'_trace.json')['perch']
            result=out[group]={}
            for p in rows:
                for j,seed in enumerate(p['seeds']):
                    k=f"{p['index']:02d}-{j}"
                    plan=page.evaluate("""([text,seed])=>{
                      const plan=engine.run(text,seed,'anchor',{});
                      mapClarity(plan,bank,'chroma',0,-1);
                      const r=perchIntent(plan,'perch',false);
                      return {objects:plan.objects.map(o=>[o.name,o.category,o.ordinal?.source||null,o.kind]),
                        kind:r.kind||null,group:!!plan.cluster}
                    }""",[p['text'],seed])
                    if k in traces:assert [o[1] for o in plan['objects']]==traces[k]['names']
                    assert bool(plan['kind'])==bool(hashes['perch'][k][1]),(group,k)
                    result[k]=plan
    write('coverage.json',out)

def report():
    for group,rows in read('coverage.json').items():
        def photos(r):return {o[2] for o in r['objects'] if o[2] is not None}
        reused=[o[2] for r in rows.values() for o in r['objects'] if o[2] is not None]
        changes=[not photos(v).isdisjoint(photos(rows[k[:-1]+'1'])) for k,v in rows.items()
                 if k.endswith('0') and photos(v) and photos(rows[k[:-1]+'1'])]
        print(group,len(rows),'images, with ordinal subject',sum(bool(photos(r)) for r in rows.values()),
              'instances',len(reused),'distinct source photos',len(set(reused)),
              'seed pairs sharing at least one source',sum(changes),'/',len(changes))
        if group=='natural':
            rows=[r for k,r in rows.items() if int(k[:2]) in SUPPORT]
            print('reviewed natural support',len(rows),'active',sum(bool(r['kind']) for r in rows),
                  'actors',sum(any(o[3]=='actor' for o in r['objects']) for r in rows),
                  'not two subjects',sum(len(r['objects'])!=2 for r in rows))

if __name__=='__main__':
    if '--measure' in __import__('sys').argv:measure()
    report()
