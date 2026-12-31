"""Post hoc clothing attachment experiment. No changes to the main benchmark."""
import json,re,sys
from pathlib import Path
from plan import read,save,sha
from stream import encode,COLORS
from enact import Enact
from framing import move

UPPER={'jacket','coat','sweater','sweatshirt','shirt','t-shirt','jersey','sportswear','suit','blouse','hoodie','life jacket'}
LOWER={'jeans','pants','shorts','trousers','slacks'}
def attach(e,p):
    actors=[i for i,l in enumerate(p['layers']) if 'figure' in l]
    if len(actors)!=1:return False
    who=actors[0];actor=p['layers'][who]
    fields={}
    for tr in e.rewrite(p['text'])[1]:
        word=tr['phrase'].lower()
        if word not in UPPER|LOWER:continue
        prefix=p['text'][:tr['span'][0]].lower()
        # Never transfer a loose garment described as held or displayed.
        match=re.search(r'\b(?:in|wearing|with|wears|dressed in)\s+((?:[a-z-]+\s+){0,4})$',prefix)
        if not match:continue
        attrs=match[1].split()
        if set(attrs)&{'holding','beside','carrying','above','below','under','near','on','behind','of','and'}:continue
        part='shirt' if word in UPPER else 'pants'
        color=next((w for w in reversed(attrs) if w in COLORS),None)
        fields[tr['kind']]=dict(part=part,garment=word,color=color)
    omit=[i for i,l in enumerate(p['layers']) if l['kind'] in fields]
    if not omit:return False
    pal=actor['figure']['palette']
    for a in fields.values():
        if a['color']:pal[a['part']]=COLORS[a['color']]
    keep=[i for i in range(len(p['layers'])) if i not in omit]
    p['bound']=dict(fields=fields,removed=omit,actor=keep.index(who))
    edge=p['changes81'].get('edge')
    if edge:
        for x in ['a','b']:
            if edge[x] in omit:edge[x]=who
            edge[x]=keep.index(edge[x])
        if edge['a']==edge['b']:p['changes81'].pop('edge')
        else:
            # Reassign the old layout slot to the wearer. Retain the two original targets.
            for field,target in zip(['a','b'],edge['after']):
                if keep[edge[field]]==who:move(actor,target)
    if 'actors' in p['changes81']:p['changes81']['actors']=[keep.index(who)]
    p['layers']=[p['layers'][i] for i in keep]
    return True

class Bound(Enact):
    def plan(self,text,seed):
        p=super().plan(text,seed)
        attach(self,p)
        return p

def render():
    e=Bound()
    for g in ['focus','fresh','natural']:
        out=Path('attachment',g,'bound')
        out.mkdir(parents=True,exist_ok=True)
        ps=read('holdout' if g=='fresh' else g)
        plans=read(g+'_enact')
        hashes={};decisions={}
        for k,v in plans.items():
            if not any('figure' in a for a in v['layers']):continue
            p=e.plan(ps[int(k[:2])]['text'],v['seed'])
            if 'bound' not in p:continue
            data=encode(e.render(p));(out/(k+'.png')).write_bytes(data)
            hashes[k]=[sha(data),0];decisions[k]=p['bound']
        save('attachment/'+g+'_hashes',{'bound':hashes})
        save('attachment/'+g+'_edits',decisions)
        print(g,len(hashes),flush=True)
        for f in ['focus','natural','holdout','fresh_targets']:
            q=Path('attachment',f+'.json')
            if not q.exists():q.symlink_to('../'+q.name)

def report():
    import numpy as np
    from report import interval
    out={}
    for g in ('focus','fresh','natural'):
        edits=read('attachment/'+g+'_edits')
        assert set(edits)==set(read('attachment/'+g+'_hashes')['bound'])
        if not edits:continue
        groups=[int(k[:2])//(2 if g=='focus' else 1) for k in sorted(edits)]
        scores={(s['method'],s['key']):s for s in read(g+'_scores')+read('attachment/'+g+'_scores')}
        rows=out[g]=dict(n=len(edits),clusters=len(set(groups)))
        for m in ('align','aesthetic','rank','seed_distance'):
            def metric(method):
                if m=='seed_distance':return np.array([scores[method,k[:-1]+'0'][m] for k in sorted(edits)])
                x=np.array([scores[method,k][m] for k in sorted(edits)])
                return (x==1).astype(float) if m=='rank' else x
            a,b=metric('enact'),metric('bound')
            rows[m]=dict(enact=round(float(a.mean()),6),bound=round(float(b.mean()),6),delta=interval(b-a,groups))
        print(g,rows)
    save('bindings',out)
def pack():
    import zipfile
    with zipfile.ZipFile('attachments.zip','w') as z:
        for f in sorted(Path('attachment').glob('*_*.json')):
            if not f.is_symlink():z.writestr(zipfile.ZipInfo(str(f)),f.read_bytes(),compress_type=zipfile.ZIP_DEFLATED)
if __name__=='__main__':
    if 'render' in sys.argv:render()
    if 'report' in sys.argv:report()
    if 'pack' in sys.argv:pack()
