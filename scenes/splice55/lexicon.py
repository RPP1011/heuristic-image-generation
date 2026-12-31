"""Compile category descendants from WordNet 3.0. Use only explicit noun senses."""
import json,sys,hashlib,urllib.request,zipfile,re
from pathlib import Path
from collections import defaultdict
from plan import save,root
url='https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/wordnet.zip'
# The semantic anchors are fixed at the level of a subset of the COCO labels.
names="""person.n.01 bicycle.n.01 car.n.01 motorcycle.n.01 airplane.n.01 bus.n.01 train.n.01 truck.n.01 boat.n.01
bird.n.01 cat.n.01 dog.n.01 horse.n.01 sheep.n.01 cow.n.01 elephant.n.01 bear.n.01 zebra.n.01 giraffe.n.01
backpack.n.01 umbrella.n.01 handbag.n.01 suitcase.n.01 ski.n.01 snowboard.n.01 skateboard.n.01 surfboard.n.01
bottle.n.01 cup.n.01 fork.n.01 knife.n.01 spoon.n.01 bowl.n.03 banana.n.02 apple.n.01 sandwich.n.01 pizza.n.01 cake.n.03
chair.n.01 couch.n.01 bed.n.01 bench.n.01 toilet.n.02 laptop.n.01 oven.n.01 refrigerator.n.01 book.n.01 clock.n.01 vase.n.01""".split()
def main():
    raw=Path('wordnet.zip')
    if not raw.exists():urllib.request.urlretrieve(url,raw)
    assert hashlib.md5(raw.read_bytes()).hexdigest()=='b3f38606f626e54c6f060548546f71f0'
    from nltk import data
    Path('corpora').mkdir(exist_ok=True)
    if not Path('corpora/wordnet.zip').exists():Path('corpora/wordnet.zip').symlink_to('../wordnet.zip')
    data.path.insert(0,str(Path.cwd()))
    with zipfile.ZipFile(raw) as z:
        Path('WORDNET-LICENSE').write_bytes(z.read('wordnet/LICENSE'))
        # NLTK also looks up the reader via its corpus loader.
    from nltk.corpus import wordnet as wn
    allowed=set(json.loads(Path('selected.json').read_text()))
    nouns=defaultdict(set)
    for key in names:
        syn=wn.synset(key)
        label=key.split('.')[0]
        if label=='ski':label='skis'
        assert label in allowed, label
        print(key, syn.definition())
        for s in [syn,*syn.closure(lambda t:t.hyponyms())]:
            for l in s.lemmas():
                k=l.name().lower().replace('_',' ')
                if re.fullmatch('[a-z]+(?: [a-z]+){0,2}',k) and len(k)>=3 and k not in allowed:
                    senses=wn.synsets(l.name(),pos=wn.NOUN)
                    if label=='person' and any(v.lexname()=='noun.animal' for v in senses):continue
                    if senses[0]==s:nouns[k].add(label)
    exclude=set('left right part third back end field shadow time line piece center round play watch play top wall picture scene photo image side sky group row young old male female good light ground front plane red blue green black white orange can head body middle bottom view short face hair sport letter apple country bill motion action sun glass couple night day handle case lot background object police floor figure land man standing single color set show game passenger eye hand number home school'.split())
    words={k:next(iter(v)) for k,v in nouns.items() if len(v)==1 and k not in exclude}
    save('lexicon',words)
    print(len(words),'entries')
if __name__=='__main__':main()
