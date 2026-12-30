"""Freeze the old split plus 48 authored additions before scoring."""
from pathlib import Path
import hashlib,json,random

ROLES=['wheels','ears','wings','smile','handle','dial']
LABELS=['two wheels','two rabbit ears','a pair of wings','a smiling face','a mug handle','clock hands']
ADDED=[
 ('mailbox','A red mailbox on two black wheels.'),
 ('tooth','A tooth sporting pink bunny ears.'),
 ('acorn','An acorn with a pair of butterfly wings.'),
 ('moon','A silver moon with a smiling face.'),
 ('lemon','A lemon with a green mug handle.'),
 ('cloud','A cloud with clock hands.'),
 ('radio','A little blue radio with two wheels.'),
 ('onion','A purple onion wearing rabbit ears.'),
 ('laptop','An open laptop with golden wings.'),
 ('broccoli','Broccoli with a happy face.'),
 ('popsicle','A pink popsicle with a blue handle.'),
 ('sun','A round sun with black clock hands.'),
 ('piano','A miniature piano on wheels.'),
 ('egg','A white egg with two ears.'),
 ('diamond','A diamond with bat wings.'),
 ('hot air balloon','A hot air balloon with a smiling face.'),
 ('cupcake','A cupcake with a turquoise handle.'),
 ('television','A television with clock hands.'),
 ('shoe box','A shoe box on two wheels.'),
 ('flower','A flower having two rabbit ears.'),
 ('key','A bronze key with wings.'),
 ('sandwich','A sandwich with a happy face.'),
 ('bucket','A bucket with a red mug handle.'),
 ('baseball','A baseball sporting clock hands.')]
OPEN=[
 'A polished wooden violin lying diagonally on a white tablecloth.',
 'A side view of a turquoise bicycle with a striped canvas saddlebag.',
 'A bright yellow submarine drifting in a dark blue sea.',
 'A ceramic green vase in a shaft of sunlight.',
 'A sketched palm tree leaning to the left in a strong wind.',
 'A single purple butterfly resting on the tip of a shoe.',
 'A white sailboat in front of distant pink mountains.',
 'A basket filled with green apples and a single orange.',
 'A silver trumpet on a black velvet cushion.',
 'A child in a knitted cap holding a snow globe.',
 'A seagull standing on the head of a marble statue.',
 'A red lighthouse beneath an aurora, long exposure.',
 'A bustling indoor vegetable market seen from a mezzanine.',
 'A portrait of an elderly tailor threading a needle, soft window light.',
 'A slow shutter photo of cyclists racing through a tunnel.',
 'Two dogs chasing the same frisbee across wet grass.',
 'A torn concert ticket printed with the words ROW FIVE.',
 'A blueprint of a suspension bridge showing the cables and footings.',
 'A spiral staircase carved into a giant tree trunk.',
 'Three pears on the left of a white jug and two lemons on its right.',
 'A tiled courtyard after a storm, seen through an archway.',
 'A hummingbird sipping from a purple flower in a botanical engraving.',
 'A pair of transparent green dice rolling across a felt table.',
 'An astronaut repairing a satellite with Earth reflected in the visor.']

def manifest():
    raw=(Path(__file__).resolve().parent/'../assembly/prompts.json').read_bytes()
    assert hashlib.sha256(raw).hexdigest()=='01da06dfd56993c8368bec77cc27b28a62263bcbd23bc818912c1bc394aba28b'
    rows=json.loads(raw)
    rand=random.Random(697421)
    def put(group,text,**fields):
        rows.append(dict(index=len(rows),group=group,text=text,seeds=[rand.randrange(2**31) for _ in range(2)],**fields))
    for i,(host,text) in enumerate(ADDED):put('new_parts',text,host=host,roles=[ROLES[i%6]])
    for text in OPEN:put('new_open',text)
    assert len(set(r['text'] for r in rows))==144
    return rows

HOSTS=list(dict.fromkeys(p['host'] for p in manifest() if 'host' in p))

if __name__=='__main__':
    path=Path('prompts.json')
    raw=(json.dumps(manifest(),indent=2)+'\n').encode()
    if path.exists():assert path.read_bytes()==raw
    path.write_bytes(raw)
    print(hashlib.sha256(raw).hexdigest())
