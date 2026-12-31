"""Exploratory same-seed intervention test. A byte change alone is not success."""
from stream import *
from plan import save,sha
from collections import Counter

cases={
    'relation':[
        ('a cat {} a dog','above','below'),
        ('an apple {} a bowl','to the left of','to the right of'),
        ('a horse {} a car','in front of','behind'),
        ('a chair {} a table','near','far from'),
        ('a dog {} a car','inside','beside'),
        ('a bowl {} a table','under','over'),
        ('a bird {} a boat','to the right of','to the left of'),
        ('a cat {} a bed','on','beside')],
    'action':[
        ('a horse {}','running','sleeping'),
        ('a dog {}','jumping','sitting'),
        ('a cat {} a bird','chasing','watching'),
        ('a person {} a bicycle','riding','pushing'),
        ('a person {} a ball','throwing','catching'),
        ('a bird {}','flying','perching'),
        ('a person {}','waving','dancing'),
        ('a bear {}','walking','standing')],
    'appearance':[
        ('a {} car','red','blue'),
        ('a {} apple','red','green'),
        ('a {} chair','wooden','metal'),
        ('a {} vase','striped','spotted'),
        ('a {} cat','white','black'),
        ('a {} bowl','yellow','purple'),
        ('a {} clock','square','round'),
        ('a {} dog','wet','dry')],
    'style':[
        ('a {} of a horse','watercolor','photo'),
        ('a {} of an apple','line drawing','photograph'),
        ('a {} of a dog','painting','pencil sketch'),
        ('a {} of a chair','woodcut','blueprint'),
        ('a {} of a cat','cartoon','photo'),
        ('a {} of a bicycle','pastel drawing','silhouette'),
        ('a {} of a bear','photograph','sketch'),
        ('a {} of a bird','watercolor','charcoal drawing')]
}
def main():
    e=Stream('guided')
    rows=[]
    for group,items in cases.items():
        totals=Counter()
        for fmt,a,b in items:
            texts=[fmt.format(x) for x in (a,b)]
            for seed in (52721,41180):
                ps=[e.plan(text,seed) for text in texts]
                data=[encode(e.render(p)) for p in ps]
                same=data[0]==data[1]
                def signature(p):
                    return [p['setting'],p['relation'],[[r[k] for k in ('kind','x','y','extent','tone')] for r in p['layers']]]
                layout=signature(ps[0])!=signature(ps[1])
                donors=[l['donors'] for l in ps[0]['layers']]!=[l['donors'] for l in ps[1]['layers']]
                totals.update(dict(same=int(same),layout=int(layout),donors=int(donors)))
                rows.append(dict(group=group,texts=texts,seed=seed,same=same,layout=layout,donors=donors,hashes=[sha(x) for x in data]))
        print(group,totals,flush=True)
    save('probe',rows)
    print('PROBED')
if __name__=='__main__':main()