"""Audit concept counts on fixed triples, direct noun controls and rephrasings."""
from reading import Reading,normalize_subjects
from plan import read,save,sha
from stream import encode
from collections import Counter
def test():
    for text in ['a tin can on a table','the red can','a pair of shoes','a can of soup','a pair of dogs']:
        assert normalize_subjects(text)==text
    e=Reading()
    for text in ['a can','I can see a can','a tin can on a table']:
        assert sum(l['kind']=='region192' for l in e.plan(text,27)['layers'])==1
    for text in ['We can hear a dog','You can find a car','She can hold a phone']:
        assert not any(l['kind']=='region192' for l in e.plan(text,27)['layers'])
    rows=read('focus_guard');results=[]
    for q in read('focus'):
        t=q['text'];i=q['index'];k=f'{i:02d}-0'
        expected=Counter(q['pair'])
        before=[l['kind'] for l in rows[k]['layers']]
        changed=normalize_subjects(t)!=t
        p=e.plan(t,q['seeds'][0])
        after=[l['kind'] for l in p['layers']]
        if not changed:assert after==before
        alternate=e.plan('We can observe '+', '.join(q['pair'])+'.',q['seeds'][0])
        results.append(dict(index=i,before=before,after=after,edited=changed,original_ok=Counter(before)==expected,
            corrected_ok=Counter(after)==expected,alternate_ok=Counter(l['kind'] for l in alternate['layers'])==expected,
            linked=len(p.get('layout',{}).get('steps',[]))>=2))
    save('reading_audit',results)
    print({m:sum(q[m] for q in results) for m in ['edited','original_ok','corrected_ok','alternate_ok','linked']})
if __name__=='__main__':test()
