from render import *
with browser() as page:
    for p in read('focus.json')[::12]+read('focus.json')[1:2]+read('holdout.json')[:1]:
        for mode in ['tandem','apart']:
            b,r,_=draw(page,p['text'],874,mode)
            a=r['plan'];q=a['tandem']
            print(p['index'],mode,sha(b)[:6],q.get('source'),q['query'],[o['name'] for o in a['objects']])
            if q['active']:assert q['photo']==a['objects'][0]['ordinal']['source']
