"""Collect pose donor training caption terms. No validation captions are loaded."""
from collections import Counter,defaultdict
import zipfile,json,math,re
from pathlib import Path
def main():
    credits=json.loads(Path('actor_credits.json').read_text())
    index={v['image_id']:k for k,v in credits.items()}
    terms=defaultdict(Counter)
    with zipfile.ZipFile('anno.zip') as z:
        captions=json.loads(z.read('annotations/captions_train2017.json'))['annotations']
        for r in captions:
            k=index.get(r['image_id'])
            if k:terms[k].update(set(re.findall(r'[a-z]{3,}',r['caption'].lower())))
    assert set(terms)==set(credits)
    df=Counter(t for v in terms.values() for t in v)
    # Agreement across training captions times inverse document frequency.
    out={k:{t:round(math.log((1+len(index))/(1+df[t]))*math.sqrt(n/5),5)
        for t,n in sorted(v.items()) if n>=2 and df[t]<=.65*len(index)} for k,v in sorted(terms.items())}
    Path('words.json').write_text(json.dumps(out,indent=1)+'\n')
    print(len(out),'donors,',sum(map(len,out.values())),'terms')
if __name__=='__main__':main()
