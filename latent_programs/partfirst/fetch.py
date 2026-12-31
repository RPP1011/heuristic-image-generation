"""Small, reproducible prefixes of the Quick, Draw! simplified drawing files."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time
from urllib.parse import quote
from urllib.request import urlopen, Request

CACHE = Path("cache/partfirst")
OUT = Path("run/partfirst")
BASE = "https://storage.googleapis.com/quickdraw_dataset/full/simplified/"
DEVELOPMENT = "apple|chair|eye|airplane|cake|guitar|cat|tree|basketball|cup|fish|key".split("|")
FRESH = (
    "alarm clock|ambulance|angel|ant|axe|backpack|banana|barn|baseball bat|basket|bat|bee|"
    "bicycle|bird|book|bridge|bus|butterfly|cactus|camera|candle|car|carrot|castle|couch|cow|"
    "crab|crown|dog|donut|elephant|envelope|flower|fork|giraffe|hammer|hand|headphones|"
    "helicopter|horse|house|ice cream|ladder|octopus|owl|piano|sailboat|scissors|shoe|sun|umbrella|windmill"
).split("|")
assert len(set(DEVELOPMENT + FRESH)) == 64

def get(word):
    url = BASE + quote(word) + ".ndjson"
    path = CACHE / (word + ".ndjson")
    if not path.exists():
        for i in range(4):
            try:
                req = Request(url, headers={"Range":"bytes=0-262143"})
                with urlopen(req,timeout=25) as f:
                    lines = [f.readline() for _ in range(96)]
                assert all(line.endswith(b"\n") for line in lines), len(b"".join(lines))
                [json.loads(row)["drawing"] for row in lines]
                path.write_bytes(b"".join(lines))
                break
            except Exception as ex:
                print(word, type(ex).__name__, str(ex)[:80],flush=True)
                if i == 3:
                    raise
                time.sleep(i+1)
    data = path.read_bytes()
    rows = [json.loads(row) for row in data.splitlines()]
    assert len(rows)==96 and len(set(r["key_id"] for r in rows))==96
    drawings = [row["drawing"] for row in rows]
    assert all(d and all(len(s)==2 and len(s[0])==len(s[1]) and len(s[0])>0 for s in d) for d in drawings)
    return word, drawings, hashlib.sha256(data).hexdigest()


def run():
    CACHE.mkdir(exist_ok=True,parents=True)
    OUT.mkdir(exist_ok=True,parents=True)
    data, digests = {}, {}
    with ThreadPoolExecutor(6) as pool:
        for terms, prefix in ((DEVELOPMENT,"dev"),(FRESH,"train")):
            for word, drawings, digest in pool.map(get,terms):
                data[word] = drawings
                digests[word] = digest
            (CACHE / (prefix+".json")).write_text(json.dumps({w:d[:48] for w,d in data.items()}))
            print(prefix,len(data),flush=True)
    (CACHE/"test.json").write_text(json.dumps({w:d[48:] for w,d in data.items()}))
    manifest = dict(source=BASE,dev=DEVELOPMENT,fresh=FRESH,train=[0,48],test=[48,96],sha256=digests)
    target = OUT/"sources.json"
    if target.exists():
        assert json.loads(target.read_text())==manifest, "Mismatched source prefixes"
    else:
        target.write_text(json.dumps(manifest,indent=2)+"\n")


if __name__=="__main__":
    run()
