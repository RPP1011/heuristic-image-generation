"""The subject and seeds stay fixed as the setting changes."""
import json,random
from pathlib import Path
def generate():
    rng=random.Random(8423007)
    scenarios=[
        ('bicycle','on a snowy mountain','on a sandy beach'),
        ('dog','in a grassy park','in a living room'),
        ('backpack','in a kitchen','in a forest'),
        ('chair','on the beach','on a city sidewalk'),
        ('car','on a snowy road','on a street downtown'),
        ('horse','in a field of green grass','beside the ocean'),
        ('bench','in a snowy park','on a street between buildings'),
        ('cat','on a kitchen floor','on green grass'),
        ('umbrella','in a snowy forest','by the sea'),
        ('motorcycle','on a city street','in a meadow'),
        ('bus','in the mountains','near tall buildings'),
        ('train','in a city','in a forest'),
        ('truck','on the beach','on a mountain road'),
        ('skateboard','in a living room','on a tennis court'),
        ('suitcase','at the beach','in a bedroom'),
        ('person','in the snow','on the beach'),
        ('cow','on a street','in a field'),
        ('sheep','in a snow covered field','in green grass'),
        ('elephant','near a river','in a city'),
        ('zebra','in a field of grass','on a sandy beach'),
        ('surfboard','against a brick wall','by the ocean'),
        ('snowboard','on a snow covered hill','in a living room'),
        ('bottle','on a sandy beach','on the kitchen floor'),
        ('vase','in a bathroom','in a grassy field'),
        ('potted plant','on a sidewalk','in a living room'),
        ('bird','in the snow','on a sandy beach'),
        ('person','on a tennis court','in a kitchen'),
        ('dog','on a city street','in a forest'),
        ('skis','on a snowy mountain','on the beach'),
        ('boat','on a lake in the mountains','by a city skyline'),
        ('cat','on a snowy road','in a bedroom'),
        ('airplane','over a city','over the ocean')]
    out=[]
    for i,(name,a,b) in enumerate(scenarios):
        seeds=[rng.randrange(2**31) for _ in range(2)]
        noun=('An ' if name[0] in 'aeiou' else 'A ')+name if name!='skis' else 'A pair of skis'
        for j,x in enumerate([a,b]):
            out.append(dict(index=len(out),group=i,pair=[name],text=noun+' '+x+'.',setting=x,variant=j,seeds=seeds))
    return out
if __name__=='__main__':Path('focus.json').write_text(json.dumps(generate(),indent=1)+'\n')
