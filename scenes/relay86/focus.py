"""Two captions per situation. Change the requested interaction, keep the nouns and setting."""
from pathlib import Path
import json,random
def generate():
    cases=[
        ('man','bicycle','riding','on a city street'),
        ('woman','horse','riding','in a grassy field'),
        ('person','motorcycle','riding','on a mountain road'),
        ('man','elephant','riding','by a river'),
        ('woman','bench','sitting on','in a park'),
        ('person','chair','sitting on','in a white room'),
        ('man','couch','lying on','in a living room'),
        ('woman','bed','sitting on','in a hotel room'),
        ('man','skateboard','riding','in a plaza'),
        ('woman','snowboard','riding','on a snowy hill'),
        ('person','surfboard','riding','near the shore'),
        ('man','boat','sitting in','near the shore'),
        ('woman','suitcase','carrying','in an airport'),
        ('man','backpack','wearing','on a trail'),
        ('person','umbrella','holding','on a rainy day'),
        ('woman','handbag','carrying','on a city sidewalk'),
        ('man','tennis racket','swinging','on a tennis court'),
        ('woman','baseball bat','swinging','in a field'),
        ('man','frisbee','catching','on green grass'),
        ('woman','sports ball','kicking','on the grass'),
        ('person','kite','flying','on a beach'),
        ('woman','teddy bear','hugging','in a bedroom'),
        ('man','dog','hugging','in the garden'),
        ('woman','cat','holding','in a kitchen'),
        ('person','book','reading','in a library'),
        ('man','cup','holding','in a cafe'),
        ('woman','bottle','holding','in a restaurant'),
        ('man','cell phone','holding','on a sidewalk'),
        ('person','banana','eating','in a kitchen'),
        ('woman','sandwich','eating','on a patio'),
        ('man','laptop','using','in an office'),
        ('woman','umbrella','carrying','on the beach')]
    rng=random.Random(860633)
    out=[]
    for i,(who,obj,verb,place) in enumerate(cases):
        seeds=[rng.randrange(2**31) for _ in range(2)]
        objtext=('an ' if obj[0] in 'aeiou' else 'a ')+obj
        for j,action in enumerate([verb,'standing beside' if i<16 else 'looking at']):
            text=f'A {who} {action} {objtext} {place}.'
            out.append(dict(index=len(out),group=i,pair=['person',obj],variant=j,
                action=action,text=text,setting=place,seeds=seeds))
    return out
if __name__=='__main__':Path('focus.json').write_text(json.dumps(generate(),indent=1)+'\n')
