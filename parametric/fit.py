from traces import data,read,BOOK
from ops import factor,index,compile_doc,walk,train
from stream import write_table,read_table,pack,decode
import json
from pathlib import Path
from codec import dictionary,best
import numpy as np

def run():
    rows,split=data()
    old=read()
    ops,mapping=factor(BOOK)
    slots=index(ops)
    docs=[compile_doc(d,ops,mapping,slots) for d in old]
    train([d for d,s in zip(docs,split) if s<8],ops,slots)
    def disks(row):return sorted(tuple(map(int,d)) for d in row if d[0]>=0)
    for doc,row in zip(docs,rows):
        assert sorted(z for node in doc for z in walk(*node,ops,slots))==disks(row)
    out=dict(operators=len(ops),loops=sum(any(b[1]>1 for b in op['branches']) for op in ops))
    for k in (8,9):
        idx=np.where(split==k)[0]
        records=[docs[i] for i in idx]
        costs={}
        def report(label,table,body):
            costs[label]=dict(table=table,body=body,per_shoe=(table+body)/len(idx))
        report('previous',len(dictionary(BOOK)),sum(len(best(rows[i],BOOK)[1]) for i in idx))
        for learned in [False,True]:
            table=write_table(ops,learned)
            bits,stream=pack(records,rows[idx],ops,learned)
            got=list(decode(bits,stream,read_table(table,learned),len(idx)))
            assert got==[disks(row) for row in rows[idx]]
            report('learned' if learned else 'folded',len(table),len(bits)+8*len(stream))
        assert costs['previous']['body']==costs['folded']['body']
        out[str(k)]=dict(n=len(idx),costs=costs)
    print(out)
    Path('model.json').write_text(json.dumps(dict(ops=ops,mapping=mapping),separators=(',',':'))+'\n')
    Path('scores.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':run()
