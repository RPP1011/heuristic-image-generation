"""Follow-up after observing changes to unrelated objects under a color substitution."""
from graft import *
from splice import select
from motif import make_program
class Local(Engine):
    def __init__(self,method='local'):
        super().__init__('named')
    def plan(self,text,seed):
        p,img=super().plan(text,seed)
        p['policy']='local'
        if not p['links']:return p,img
        # The inherited view selector reads all token scores. Hide other layers' colors.
        masks=re.compile(r'\b(?:'+'|'.join(COLORS)+r')\b',re.I)
        for j,layer in enumerate(p['layers']):
            if len(self.atlas.db[layer['kind']])==1:continue
            context=masks.sub(lambda m:m[0] if m[0].lower()==layer['tone'] else 'zzqxzz',p['query'])
            alt=make_program(self.ext,context,seed)
            if [v['kind'] for v in alt['layers']]!=[v['kind'] for v in p['layers']]:continue
            layer['view']=alt['layers'][j]['view']
        return select(self.atlas,p),img
