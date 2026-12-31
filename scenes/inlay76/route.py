"""Apply a two-subject relation to the whole scene, including skeletal actors."""
from inlay import Inlay
from glaze import norm
from gesture import bounds
from actor import figure
from scenery import paint,finish
from stage import layer
from inlay import surface76,prop_layer
import numpy as np,cv2 as cv,re
PATTERN=r'^(.+?)\s+(?:on |to )?(?:the )?(left|right|top|bottom) of\s+(.+?)[.!?]?$'
class Route(Inlay):
    def __init__(self,method):
        assert method in ('reflow','pair')
        super().__init__('align')
        self.route=method
    def plan(self,text,seed):
        p=super().plan(text,seed)
        match=re.fullmatch(PATTERN,text.strip(),re.I)
        if not match:return p
        a,d,b=map(str.lower,match.groups())
        # Reflow changes geometry only. Use the existing subject words to infer order.
        if self.route=='reflow':
            if len(p['layers'])!=2 or p.get('direction'):return p
            def cost(q,t):
                s=set(norm(t).split())
                return int(norm(q['word'] or q['kind']) in s)+int('figure' in q and
                    bool(s&set('man woman boy girl person child'.split())))
            x,y=p['layers']
            if cost(x,b)+cost(y,a)>cost(x,a)+cost(y,b):p['layers']=[y,x]
        else:
            # The two calls are independent. Do not allow a noun to suppress its neighbor.
            nodes=[]
            for i,s in enumerate((a,b)):
                sub=super().plan(s,seed+7617*i)
                options=[q for q in sub['layers'] if q['word']]
                if not options:return p
                nodes.append(options[0])
            p['layers']=nodes
        p['route']=self.route;p['direction']=d
        for i,q in enumerate(p['layers']):
            sign=(-1 if d in ('left','top') else 1)*(1-2*i)
            x,y=.5+.235*sign,.5
            if d in ('top','bottom'):x,y=y,x
            q.update(x=x,y=y,extent=.39)
            if 'figure' in q:
                r=q['figure'];xy=np.array(r['xy'])/r['scale']
                lo,hi=bounds(xy);r['scale']=float(.39*1024/max(hi-lo))
                r['xy']=((xy-(lo+hi)/2)*r['scale']+[x*1024,y*1024]).round(5).tolist()
                r.pop('partner',None)
        return p
    def render(self,p):
        if p.get('route')!='pair':return super().render(p)
        bg,ink=paint(p)
        for q in p['layers']:
            if 'figure' in q:
                figure(bg,q['figure'])
                continue
            pic,m,x,y=surface76(q) if 'material' in q else prop_layer(self.lib,q)
            h,w=m.shape
            shadow=bg.copy()
            cv.ellipse(shadow,(round(x+w/2),y+h+6),(max(6,round(w*.42)),max(3,round(h*.037))),0,0,360,ink,-1,cv.LINE_AA)
            bg=cv.addWeighted(shadow,.21,bg,.79,0)
            layer(bg,pic,m,x,y)
        return finish(bg,p['seed'])
