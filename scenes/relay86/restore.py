"""Post hoc check. Add three previously filtered words only in the interaction ranker."""
from pathlib import Path
import json,re,zipfile,hashlib
import numpy as np
from plan import save,read
from fit import STOP

WORDS=('beside','sitting','standing')
def extract():
    assert set(WORDS)<=STOP
    assert hashlib.sha256(Path('anno.zip').read_bytes()).hexdigest()=='113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268'
    with zipfile.ZipFile('anno.zip') as z:
        rows=json.load(z.open('annotations/captions_train2017.json'))['annotations']
    counts={w:{} for w in WORDS}
    for row in rows:
        i=str(row['image_id'])
        for w in set(re.findall('[a-z]+',row['caption'].lower()))&set(WORDS):
            counts[w][i]=counts[w].get(i,0)+1
    save('extra_terms',counts)

def install():
    from relay import bank,corpus
    b=bank();original=b.relevance;c=corpus()
    extra={}
    for w,counts in read('extra_terms').items():
        assert w not in c.index
        ids=np.array(list(counts),dtype=int)
        at=np.searchsorted(c.ids,ids)
        assert np.array_equal(ids,c.ids[at])
        support=np.array(list(counts.values()),'f')
        boost=1.65 if w.endswith('ing') else .85
        v=np.zeros(c.n)
        v[at]=boost*(.3+.7*np.sqrt(support/5))*min(5.,np.log((c.n+1)/(1+len(at))))**.65
        extra[w]=v*c.norm
    def score(text):
        r,terms=original(text)
        for w in sorted(set(re.findall('[a-z]+',text.lower()))&set(extra)):
            r+=extra[w];terms.append(w)
        return r,terms
    b.relevance=score

if __name__=='__main__':extract()
