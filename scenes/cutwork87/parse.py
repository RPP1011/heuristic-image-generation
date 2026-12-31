"""A small explicit noun grammar, backed by caption-conditioned instance statistics."""
import re
from neighbors import corpus
COLORS={'red':[51,54,206],'blue':[191,107,49],'green':[72,149,59],'yellow':[54,208,237],
 'white':[230,233,237],'black':[40,38,38],'gray':[139,135,135],'purple':[152,60,135],
 'brown':[56,87,134],'orange':[40,132,241],'pink':[159,131,238],'beige':[165,199,219]}
ALIAS={
 'person':'man woman girl boy lady child kid player skier rider adult teenager surfer biker cyclist pedestrian passenger customer chef snowboarder athlete batter catcher pitcher worker pedestrian skater skateboarder',
 'sports ball':'ball football baseball soccer basketball volleyball',
 'dining table':'table','airplane':'plane aircraft jet','couch':'sofa',
 'refrigerator':'fridge','tv':'television','donut':'doughnut','bicycle':'bike cycle',
 'motorcycle':'motorbike','cell phone':'phone cellphone smartphone','tennis racket':'racket racquet',
 'boat':'ship sailboat','cup':'mug','wine glass':'glass','handbag':'purse',
 'dog':'puppy','cat':'kitten','laptop':'computer','car':'automobile sedan taxi','chair':'armchair',
 'bird':'duck gull pigeon eagle','train':'locomotive subway','truck':'lorry'}
COUNTS={'one':1,'two':2,'three':3,'four':4,'five':5,'pair':2,'couple':2,'many':4,'group':3,'crowd':5,'several':3,'herd':4}
def dictionary():
    forms={}
    for k in corpus().labels.values():
        for s in [k]+ALIAS.get(k,'').split():
            forms[s]=(k,1)
            if not s.endswith('s') or s.endswith('ss') or s=='bus':
                pl=s+('es' if s.endswith(('s','ch','sh','x')) else 's')
                if s.endswith('y') and s[-2] not in 'aeiou':pl=s[:-1]+'ies'
                forms[pl]=(k,2)
    for w in 'men women children people folks guys ladies'.split():forms[w]=('person',2)
    return forms
def parse(text):
    s=text.lower()
    rel=None
    for expr,name in [('in front of','front'),('behind','back'),('left of','left'),('right of','right'),
                      ('on top of','above'),('above','above'),('under','below'),('below','below'),
                      ('next to','beside'),('beside','beside')]:
        if re.search(r'\b'+expr+r'\b',s):
            rel=name;s=re.sub(r'\b'+expr+r'\b',' near ',s)
            break
    tokens=re.findall('[a-z]+|[1-5]',s)
    d=dictionary();entities=[];i=0;start=0
    while i<len(tokens):
        found=None
        for n in range(min(3,len(tokens)-i),0,-1):
            word=' '.join(tokens[i:i+n])
            if word in d:
                if word=='orange' and i+n<len(tokens) and tokens[i+n] in d:continue
                if word=='person' or not (word=='tie' and i and tokens[i-1]=='to'):
                    found=(word,n);break
        if not found:i+=1;continue
        word,n=found
        before=tokens[max(start,i-4):i]
        kind,num=d[word]
        color=next((w for w in reversed(before) if w in COLORS),None)
        count=next((COUNTS[w] if w in COUNTS else int(w) for w in reversed(before) if w in COUNTS or w.isdigit()),num)
        entities.append(dict(kind=kind,count=count,color=color,word=word))
        i+=n;start=i
    inference=corpus().infer(s)
    if not entities:
        for t in inference['classes'][:1]:
            if t['prob']>=.18:entities.append(dict(kind=t['name'],word=None,count=1,color=None))
    targets=[]
    for j,q in enumerate(entities[:6]):
        for _ in range(min(q['count'],max(1,6-len(targets)-(len(entities[:6])-1-j)))):
            targets.append(dict(kind=q['kind'],tone=q['color'],word=q['word'],mention=j))
    # A depth intervention changes only placement, size and drawing order.
    return dict(caption=' '.join(tokens),relation=rel if len(entities)>=2 else None,
                targets=targets,context=inference)
