"""CPU scene renderer with caption-selected background, placement and common illumination."""
from ground import Ground
from select84 import index,arrange
from atmosphere import grade
METHODS=['ground','shuffled','backdrop','layout','stage']
class Stage(Ground):
    def __init__(self,method='stage'):
        if method not in METHODS:raise ValueError(method)
        super().__init__('ground')
        self.variant84=method
        if method!='ground':index()
    def plan(self,text,seed):
        p=super().plan(text,seed)
        m=p['method84']=self.variant84
        if m!='ground':
            p['backdrop']=index().select(p,m=='shuffled')
            p['backdrop']['lit']=m=='stage'
            if m in ('layout','stage'):arrange(p)
        return p
    def render(self,p):return grade(super().render(p),p)
def engine(method):return Stage(method)
