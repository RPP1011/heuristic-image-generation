"""Audit the text gate on unmasked validation captions with recorded proposals."""
from gate import decide,corpus
from fit import tokens
from plan import read,save
import json,zipfile,sys

def evaluate():
    with zipfile.ZipFile('anno.zip') as z:
        captions={r['id']:r['caption'] for r in json.load(z.open('annotations/captions_val2017.json'))['annotations']}
    d=corpus()
    evidence=[]
    for r in read('subject_rows'):
        if not r['add']:continue
        words=sorted(tokens(captions[r['caption']])&d.index.keys())
        vote=decide(dict(words=words),r['add'])
        evidence.append(dict(image=r['image'],decision=vote))
    save('filter_rows',evidence)
def report():
    decisions={r['image']:r['decision'] for r in read('filter_rows')}
    rows=read('subject_rows')
    out={}
    for m in ['raw','filtered']:
        tp=n=total=0
        for r in rows:
            keep=m=='raw' or decisions.get(r['image'],{}).get('route')=='nouns'
            a=set(r['add']) if keep else set()
            tp+=len(a&set(r['truth']));n+=len(a)
            total+=len(set(r['truth'])-set(r['named']))
        out[m]=dict(correct=tp,proposed=n,unmatched=n-tp,precision=round(tp/max(1,n),5),missing=total,recovered=round(tp/total,5))
    print(out);save('filter',out)
if __name__=='__main__':
    if '--report' not in sys.argv:evaluate()
    report()
