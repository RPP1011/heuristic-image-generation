"""Predefined text-only split, independent of the rendered programs and both scoring models."""
import json,random,hashlib
from pathlib import Path

HELD='owl|submarine|lighthouse|cello|helicopter|raccoon|lobster|pear|mosquito|pickup truck|shark|arm|rabbit|alarm clock|canoe|flamingo|barn|mug|light bulb|tent|panda|swan|television|motorbike'.split('|')
SEEN='dragon|butterfly|cactus|guitar|piano|octopus|pineapple|umbrella|bicycle|camera|house|teapot|apple|mushroom|scissors|sailboat|donut|elephant|key|hammer|castle|rainbow|snail|penguin'.split('|')
PAIRS=[
 ('a star','a crescent moon'),('a pencil','a book'),('a blue fish','a pink flower'),
 ('a red leaf','a green tree'),('a yellow sun','a purple cloud'),('a gray cat','a brown dog'),
 ('a carrot','a strawberry'),('a candle','a bottlecap'),('a shoe','a baseball bat'),
 ('a black hat','a red bowtie'),('a clock','a coffee cup'),('a blue car','a green bus')]
OPEN=[
 'A photograph of an orange fox beside a fallen log in a forest.',
 'A dragon sleeping on the roof of a castle in the rain.',
 'A glass teapot pouring tea into two cups, viewed from above.',
 'An old man riding a red bicycle uphill on a cobblestone street.',
 'A jellyfish drifting above a sunken ship in clear blue water.',
 'Two penguins facing each other on an iceberg at sunrise.',
 'A wool hat with a gold star stitched onto the brim.',
 'A realistic bowl of fresh strawberries on a kitchen table.',
 'A large elephant and a tiny mouse sharing an umbrella.',
 'A watercolor landscape with a mountain reflected in a lake.',
 'A brown dog catching a green ball in midair.',
 'A storefront with a hand painted sign reading BLUE MOON.',
 'A portrait of a woman with curly black hair and red glasses.',
 'A small yellow bird perched on a purple guitar.',
 'A blue whale beneath the northern lights.',
 'A cutaway model of a steam engine with polished brass gears.',
 'A tall stack of pancakes drizzled with syrup and topped with berries.',
 'A violinist performing in an ornate concert hall.',
 'Three red apples in a row on a white shelf.',
 'A detailed ink drawing of an astronaut holding a sunflower.',
 'A silver robot watering a potted cactus on a balcony.',
 'A macro photograph of a honeybee resting on a white flower.',
 'A stone bridge across a river at sunset, in oil paint.',
 'A little green frog peeking out of a pink birthday cake.']

def manifest():
    rand=random.Random(66213)
    seeds=lambda:[rand.randrange(2**31) for _ in range(2)]
    rows=[]
    def put(group,text,keys,**extra):
        rows.append(dict(index=len(rows),group=group,text=text,seeds=keys,**extra))
    for i,(a,b) in enumerate(PAIRS):
        keys=seeds()
        for h in (['left of','right of'] if i%2==0 else ['above','below']):
            put('relations',f'An illustration of {a} {h} {b}.',keys,relation=h,pair=i)
    for group,words in [('held',HELD),('seen',SEEN)]:
        for j,noun in enumerate(words):
            phrase=('an ' if noun[0] in 'aeiou' else 'a ')+noun
            put(group,['A colored drawing of ','A simple illustration of ','A pen sketch of ','An imaginative portrait of '][j%4]+phrase+' on cream paper.',seeds(),target=noun)
    for text in OPEN:put('open',text,seeds())
    assert len(set(HELD+SEEN))==48 and len(set(p['text'] for p in rows))==96
    return rows

if __name__=='__main__':
    path=Path('prompts.json')
    raw=(json.dumps(manifest(),indent=2)+'\n').encode()
    if path.exists():assert path.read_bytes()==raw
    path.write_bytes(raw)
    print(hashlib.sha256(raw).hexdigest())
