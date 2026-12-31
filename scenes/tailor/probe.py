from render import *
with browser() as page:
    for i,t in enumerate(['A man standing beside a bicycle.','A woman sitting on a bench.','a herd of giraffes','people holding umbrellas']):
        for m in ['perch','whole','tailor']:
            b,r,_=draw(page,t,874,m)
            print(i,m,sha(b)[:10],[(x['id'],x['before'],x['after']) for x in r['plan']['tailor']['people']])
