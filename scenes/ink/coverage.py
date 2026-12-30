"""Post hoc audit of literal named subjects on 38 concrete PartiPrompts rows.
Checks the proposed object list, not pixels, adjective binding or visual correctness.
This module is never imported by the generator.
"""
import json
from pathlib import Path
# Each entry requires all groups, vertical bar denotes accepted synonyms.
WANTED={
 1373:'gecko|lizard hat flag',1454:'bear',1105:'sloth',1198:'pig',
 526:'ladder tree',524:'sneaker|shoe',162:'block|brick',190:'ball',
 742:'house',1428:'hamster dragon',1451:'pond|lake bridge',
 1071:'pepper|bell_pepper',67:'cup',722:'bowl soup',
 1002:'circle square',124:'sphere|ball',1007:'sphere|ball box',
 488:'chair painting|picture_frame',1605:'wall',1217:'chair painting|picture_frame',
 965:'moon jupiter|planet',115:'street|road',830:'piano net',215:'jupiter|planet',
 1333:'man|person door',679:'child|person trampoline',655:'woman|person',374:'dog woman|person',
 1209:'tree flower',609:'flower vase',556:'tree|apple_tree garden',1287:'plant|house_plant flower',
 1154:'car road|street',219:'airplane',573:'car beach',344:'hot_air_balloon moon',
 324:'pyramid parthenon',980:'vase chair'
}

def main():
    rows=json.loads(Path('broad.json').read_text())
    print('reviewed prompts',len(WANTED))
    for mode in ['snap','scene']:
        groups={'zero':[],'some':[],'all':[]}
        for r in rows:
            if r['method']!=mode or r['row'] not in WANTED:continue
            have={s.lower().replace(' ','_') for s in r['objects']}
            hit=[bool(set(term.split('|'))&have) for term in WANTED[r['row']].split()]
            typ='all' if all(hit) else 'some' if any(hit) else 'zero'
            groups[typ].append(r['rank']==1)
        assert sum(map(len,groups.values()))==2*len(WANTED)
        print(mode,{k:dict(images=len(v),retrieved=sum(v)) for k,v in groups.items()})
if __name__=='__main__':main()
