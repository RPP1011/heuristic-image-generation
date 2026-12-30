"""Execute parameterized programs against fitted operator statistics.

A program is an instruction ID, a list of literal local disks [x,y,r], or a
dictionary with an operator number, a count and optional subprograms. The
continuous editor is separate from the lossless stream decoder.
"""
import cmath
import json
from math import radians
from pathlib import Path
from ops import index

class Pen:
    def __init__(self,model=None):
        if model is None:
            model=json.loads(Path(__file__).with_name('model.json').read_text())
        self.ops=model['ops']
        self.slots=index(self.ops)

    def run(self,program,at=0j,frame=1+0j,depth=0):
        """A complex frame combines uniform scale and rotation."""
        if depth>32:raise ValueError('Nesting too deep')
        if isinstance(program,int):
            if program<8:
                program=[[0,0,2*program+1.5]]
            else:
                j,t,n=self.slots[program-8]
                program=dict(op=j,tail=t,count=n)
        if isinstance(program,list):
            for x,y,r in program:
                pt=at+frame*complex(x,y)
                yield pt.real,pt.imag,r*abs(frame)
            return
        op=self.ops[program['op']]
        count=program.get('count',1)
        if not isinstance(count,int) or not 0<=count<=32:
            raise ValueError('Use an integer count in [0,32]')
        step=complex(*op['step'])
        for weight,mode in zip(program.get('axes',[0,0]),op['modes']):
            step+=weight*complex(*mode)
        factor=cmath.rect(program.get('taper',1),radians(program.get('turn',0)))
        for _ in range(count):
            yield from self.run(program.get('head',op['head']),at,frame,depth+1)
            at+=step*frame
            frame*=factor
        yield from self.run(program.get('tail',op['branches'][0][0]),at,frame,depth+1)

if __name__=='__main__':
    pen=Pen()
    # First deposit three stamps, then continue with two stamps of a different type.
    nested=dict(op=14,count=3,turn=6,taper=.97,tail=dict(op=1,count=2))
    print(list(pen.run(nested)))
