"""The two representations use the same 12-bit positions and 4-bit radii.

A 7-bit count (0..64) prefixes every program. If it pays, arrange macro
calls before terminals, and store an extra 6-bit count (1..32). One selector
bit chooses this encoding or the flat fallback for each shoe.
"""
from grammar import original,parse,expand

def field(x,width):
    assert 0<=x<1<<width
    return format(x,'0%db'%width)

def dictionary(rules):
    return field(len(rules),8)+''.join(field(i,8)+field(j,8)+field(a+4,4)+field(b+4,4)
                                     for i,j,a,b,_ in rules)

class Reader:
    def __init__(self,text):
        self.text=text
        self.index=0
    def get(self,width):
        self.index+=width
        assert self.index<=len(self.text)
        return int(self.text[self.index-width:self.index],2)

def unpack(text):
    src=Reader(text)
    rules=[(src.get(8),src.get(8),src.get(4)-4,src.get(4)-4,None)
           for _ in range(src.get(8))]
    assert src.index==len(text)
    return rules

def payload(code,args):
    if code<8:return field(args,1)
    a,b,l,r=args
    return field(a+4,3)+field(b+4,3)+payload(8 if isinstance(l,tuple) else 0,l)+payload(8 if isinstance(r,tuple) else 0,r)

def cost(node):
    code,_,_,args=node
    return 12+(8 if code>=8 else 3)+len(payload(code,args))

def encode(nodes):
    nm=sum(a[0]>=8 for a in nodes)
    header=field(len(nodes),7)+(field(nm,6) if nm else '')
    def record(code,x,y,args):
        return field(code,8 if code>=8 else 3)+field(x,6)+field(y,6)+payload(code,args)
    return header+''.join(record(*a) for a in sorted(nodes,reverse=True))

def decode(bits,rules):
    src=Reader(bits)
    has_rules=src.get(1)
    n=src.get(7)
    nm=src.get(6) if has_rules else 0
    def args(code):
        if code<8:return src.get(1)
        i,j=rules[code-8][:2]
        return src.get(3)-4,src.get(3)-4,args(i),args(j)
    leaves=[]
    for k in range(n):
        c=src.get(8 if k<nm else 3)
        leaves.extend(expand((c,src.get(6),src.get(6),args(c)),rules))
    assert src.index==len(bits)
    return sorted(leaves)

def best(row,rules):
    plain=original(row)
    parsed=parse(row,rules)
    a=encode(plain)
    b=encode(parsed)
    if len(b)<len(a):return parsed,'1'+b
    return plain,'0'+a
