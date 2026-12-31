"""Same setting, swap only the requested subject. Independently evaluate both targets."""
from pathlib import Path
import json,random
def generate():
    scenarios=[
        ('bicycle','motorcycle','on a city street'),
        ('dog','cat','on a grassy lawn'),
        ('car','bus','on a road through the mountains'),
        ('chair','couch','in a sunny living room'),
        ('horse','cow','in a meadow'),
        ('giraffe','zebra','under a tree'),
        ('train','truck','in the snow'),
        ('bench','bicycle','in a park by a lake'),
        ('backpack','suitcase','on the floor of a bedroom'),
        ('cup','bottle','on a counter in a kitchen'),
        ('laptop','tv','in a small room'),
        ('elephant','sheep','in a field of tall grass'),
        ('apple','orange','in a white bowl'),
        ('vase','potted plant','by a large window'),
        ('pizza','cake','on a dining table'),
        ('clock','tv','on a brick wall'),
        ('boat','airplane','near a city skyline'),
        ('bird','dog','in a snowy forest'),
        ('horse','motorcycle','on a sandy beach'),
        ('cat','backpack','on a kitchen floor'),
        ('umbrella','surfboard','by the ocean'),
        ('bus','elephant','on a street downtown'),
        ('sheep','train','in the mountains'),
        ('boat','cow','beside a river'),
        ('truck','skateboard','on a quiet road'),
        ('car','chair','in a grassy park'),
        ('teddy bear','laptop','on a bed'),
        ('banana','cell phone','on a wooden table'),
        ('sandwich','cup','on a stone counter'),
        ('book','bottle','on a shelf'),
        ('toilet','refrigerator','in a tiled room'),
        ('bed','dining table','inside an empty house')]
    rng=random.Random(853331)
    out=[]
    for i,(a,b,where) in enumerate(scenarios):
        seeds=[rng.randrange(2**31) for _ in range(2)]
        for j,name in enumerate((a,b)):
            noun=('An ' if name[0] in 'aeiou' else 'A ')+name
            out.append(dict(index=len(out),group=i,pair=[a,b],subject=name,variant=j,
                text=noun+' '+where+'.',setting=where,seeds=seeds))
    return out
if __name__=='__main__':Path('focus.json').write_text(json.dumps(generate(),indent=1)+'\n')
