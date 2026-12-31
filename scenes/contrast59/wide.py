"""Coverage-matched follow-up. No new class names or evaluation outcomes are read."""
from contrast import *
def expand():
    by_term={}
    for c,rows in read('shortlist').items():
        for r in rows:
            by_term.setdefault(r['phrase'],[]).append((r['score'],c))
    size=len(read('inferred'))
    result=dict(read('learned'))
    options=[]
    for k,entries in by_term.items():
        if k in result:continue
        entries.sort(reverse=True)
        s,c=entries[0]
        penalty=max(0.,1.5-(s-entries[1][0])) if len(entries)>1 else 0.
        options.append((s-penalty,k,c))
    for _,word,c in sorted(options,reverse=True):
        if len(result)>=size:break
        result[word]=c
    assert len(result)==size
    save('matched',result)
    print(len(result),'MATCHED')
class Wide(Engine):
    def __init__(self,method):
        super().__init__('blind' if method=='matched' else method)
        if method=='matched':
            self.terms=self.learned=read('matched')
            self.arm=method
if __name__=='__main__':expand()
