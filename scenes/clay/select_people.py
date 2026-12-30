from pathlib import Path
import zipfile,json,random,re,hashlib
def main():
    base=Path('people');base.mkdir(exist_ok=True)
    seen={p['image'] for p in json.loads(Path('external/prompts.json').read_text())}
    rng=random.Random(551274)
    with zipfile.ZipFile('anno.zip') as z:
        choices=sorted(json.load(z.open('annotations/captions_val2017.json'))['annotations'],key=lambda r:r['id'])
    rng.shuffle(choices)
    rows=[]
    for c in choices:
        if c['image_id'] in seen or not re.search(r'\b(person|people|men|man|woman|women|boy|girl|child|children|player|players)\b',c['caption'].lower()):continue
        seen.add(c['image_id'])
        rows.append(dict(index=len(rows),image=c['image_id'],caption=c['id'],text=c['caption'].strip(),
                         seeds=[rng.randrange(2**31) for _ in range(2)]))
        if len(rows)==32:break
    raw=json.dumps(rows,indent=2)+'\n'
    path=base/'prompts.json'
    if path.exists():assert path.read_text()==raw
    path.write_text(raw)
    print(hashlib.sha256(raw.encode()).hexdigest())
    print('\n'.join(p['text'] for p in rows))
if __name__=='__main__':main()
