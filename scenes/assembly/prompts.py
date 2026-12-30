"""Authored before generating images. No completed hybrid is used in fitting."""
import hashlib,json,random
from pathlib import Path

ROLES=['wheels','ears','wings','smile','handle','dial']
LABELS=['two wheels','two rabbit ears','a pair of wings','a smiling face','a mug handle','clock hands']
HOSTS=['teapot','apple','banana','toaster','pear','hamburger','shoe','mushroom',
       'hot dog','house','cactus','strawberry','suitcase','vase','chair','book',
       'fish','whale','ice cream','pencil','pillow','bread','camera','guitar',
       'pineapple','backpack','watermelon','donut','pizza','light bulb',
       'hat','bathtub','potato','tent','sofa','lantern']
# The single-role order is balanced, including the second member of each pair.
PAIRS=[(0,2),(1,3),(2,4),(3,5),(4,0),(5,1),
       (0,3),(1,4),(2,5),(3,0),(4,1),(5,2),
       (0,1),(1,2),(2,3),(3,4),(4,5),(5,0),
       (0,4),(1,5),(2,0),(3,1),(4,2),(5,3)]
DOUBLE=[(1,0),(2,3),(4,0),(1,2),(2,0),(1,3),(4,2),(3,0),(1,4),(2,5),(1,5),(4,5)]
OPEN=[
 'An overhead photograph of sliced peaches and basil on a blue ceramic plate.',
 'Two wet sparrows huddling beneath a yellow umbrella at a bus stop.',
 'A watercolor of a lighthouse on a cliff reflected in a tide pool.',
 'A macro photograph of frost crystals growing along the rim of a glass.',
 'An old red tram turning past a tiled fountain in Lisbon at sunset.',
 'A wooden sign that reads FRESH BREAD above a bakery entrance.',
 'A portrait of a violinist tuning her instrument backstage, in black and white.',
 'Three white chess pawns surrounding one black knight.',
 'Sunbeams cutting through steam in the interior of a railway station.',
 'A green parrot perched on the right shoulder of a pirate.',
 'A charcoal drawing of two hands tying a shoelace.',
 'A satellite view of a winding river crossing a salt flat.',
 'A square of folded red linen underneath a white porcelain teacup.',
 'An orange tabby cat asleep inside an open suitcase full of clothes.',
 'A product photograph of a transparent phone case on polished concrete.',
 'A penguin in a spacesuit playing a saxophone on the moon.',
 'A rainy alley with bright neon reflections in a puddle, cinematic still.',
 'A tiny wooden boat floating inside a glass bottle sealed with a cork.',
 'A low angle photograph of a snowboarder jumping over the camera.',
 'A blue triangle inside a yellow circle, with a red square to the left.',
 'A Victorian greenhouse constructed entirely from spun sugar.',
 'A copper kettle pouring hot water into a paper filter.',
 'A minimalist travel poster with the words VISIT MARS and two moons.',
 'A panoramic oil painting of horses crossing a snowy mountain pass.']

def manifest():
    rand=random.Random(97124)
    seeds=lambda:[rand.randrange(2**31) for _ in range(2)]
    rows=[]
    def put(group,text,keys,**extra):
        rows.append(dict(index=len(rows),group=group,text=text,seeds=keys,**extra))
    def article(w):return ('an ' if w[0] in 'aeiou' else 'a ')+w
    colors=['red','yellow','green','blue','purple','pink']
    for i,roles in enumerate(PAIRS):
        keys=seeds()
        body=article(colors[i%6]+' '+HOSTS[i]) if i%3!=2 else article(HOSTS[i])
        start=['An illustration of ','A sketch of ','Imagine ','Draw '][i%4]
        for role in roles:
            put('single',start+body+' with '+LABELS[role]+'.',keys,host=HOSTS[i],roles=[ROLES[role]],pair=i)
    for i,(a,b) in enumerate(DOUBLE):
        keys=seeds()
        for c,d in [('red','blue'),('blue','red')]:
            def phrase(j,color):
                return ['two @ wheels','two @ ears','@ wings','a @ smiling face','a @ handle','@ clock hands'][j].replace('@',color)
            put('binding','A drawing of '+article(HOSTS[24+i])+' with '+phrase(a,c)+' and '+phrase(b,d)+'.',
                keys,host=HOSTS[24+i],roles=[ROLES[a],ROLES[b]],colors=[c,d],pair=i+24)
    for text in OPEN:put('open',text,seeds())
    assert len(set(p['text'] for p in rows))==96
    return rows

if __name__=='__main__':
    path=Path('prompts.json')
    raw=(json.dumps(manifest(),indent=2)+'\n').encode()
    if path.exists():assert path.read_bytes()==raw
    path.write_bytes(raw)
    print(hashlib.sha256(raw).hexdigest())
