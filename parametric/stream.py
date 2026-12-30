"""Exact streams for the same disk lists. Bit fields plus one rANS stream per batch."""
from ops import index
from traces import BASE  # Makes the previous codec available beside this module.
from codec import field,Reader,encode
from grammar import original

def write_table(ops,learned):
    bits=field(len(ops),8)
    for op in ops:
        bits+=field(op['head'],8)+''.join(field(x+3,3) for x in op['offset'])
        bits+=field(len(op['branches']),8)
        for t,n in op['branches']:
            bits+=field(t,8)+'1'*(n-1)+'0'
        if learned:
            for freq in op['tables']:
                bits+='0' if freq is None else '1'+''.join(field(f,5) for f in freq[:-1])
    return bits

def read_table(bits,learned):
    src=Reader(bits)
    ops=[]
    for _ in range(src.get(8)):
        head=src.get(8)
        offset=[src.get(3)-3 for _ in range(2)]
        branches=[]
        for _ in range(src.get(8)):
            t,n=src.get(8),1
            while src.get(1):n+=1
            branches.append([t,n])
        tables=[]
        for _ in range(2):
            freq=None
            if learned and src.get(1):
                freq=[src.get(5) for _ in range(7)]
                freq.append(32-sum(freq))
            tables.append(freq)
        ops.append(dict(head=head,offset=offset,branches=branches,tables=tables))
    assert src.index==len(bits)
    return ops

L=1<<23
def entropy(symbols):
    state=L
    buf=bytearray()
    for val,f in reversed(symbols):
        start=sum(f[:val])
        while state>=(L>>5)*256*f[val]:
            buf.append(state&255)
            state>>=8
        state=((state//f[val])<<5)+state%f[val]+start
    return state.to_bytes(4,'big')+bytes(reversed(buf))

def pack(docs,rows,ops,learned):
    # Keep exactly the previous fallback decisions in all comparisons.
    slots=index(ops)
    symbols=[]
    def arg(code,a):
        if code<8:return field(a,1)
        j,t,n=slots[code-8]
        op=ops[j]
        steps,base=a
        bits=''
        for x,y,child in steps:
            for k,z in enumerate((x+4,y+4)):
                freq=op['tables'][k] if learned else None
                if freq:symbols.append((z,freq))
                else:bits+=field(z,3)
            bits+=arg(op['head'],child)
        return bits+arg(t,base)
    records=[]
    for doc,row in zip(docs,rows):
        m=sum(c>=8 for c,*_ in doc)
        # Each binary join has six offset bits and each leaf one radius bit.
        raw=original(row)
        size=7+6+12*len(doc)+8*m+3*(len(doc)-m)+6*(len(raw)-len(doc))+len(raw)
        if not m or size>=7+16*len(raw):
            records.append('0'+encode(raw))
            continue
        bits='1'+field(len(doc),7)+field(m,6)
        for c,x,y,a in sorted(doc,reverse=True):
            bits+=field(c,8 if c>=8 else 3)+field(x,6)+field(y,6)+arg(c,a)
        records.append(bits)
    return ''.join(records),entropy(symbols) if learned else b''

def decode(records,stream,ops,N):
    src=Reader(records)
    slots=index(ops)
    state=int.from_bytes(stream[:4],'big')
    pos=4
    def read(f):
        nonlocal state,pos
        if f is None:return src.get(3)-4
        k=state&31
        j=0
        while k>=f[j]:
            k-=f[j]
            j+=1
        state=f[j]*(state>>5)+k
        while state<L:
            state=(state<<8)+stream[pos]
            pos+=1
        return j-4
    def emit(c,x,y):
        if c<8:
            yield (2*c+src.get(1),x,y)
            return
        j,t,n=slots[c-8]
        op=ops[j]
        for _ in range(n):
            ax,ay=map(read,op['tables'])
            yield from emit(op['head'],x,y)
            x+=8*op['offset'][0]+ax
            y+=8*op['offset'][1]+ay
        yield from emit(t,x,y)
    for _ in range(N):
        packed=src.get(1)
        count=src.get(7)
        nm=src.get(6) if packed else 0
        row=[]
        for i in range(count):
            c=src.get(8 if i<nm else 3)
            row.extend(emit(c,src.get(6),src.get(6)))
        yield sorted(row)
    assert src.index==len(records)
    if stream:assert pos==len(stream) and state==L
