"""Check legacy outputs against the sibling study by exact PNG digest."""
from build import packed
import json
from pathlib import Path
def get(folder):
    with packed(folder) as a:
        return {k:h for h,k in (line.decode().split() for line in a.extractfile('hashes.txt'))}
if __name__=='__main__':
    old=get('../assembly/archive')
    new=get('archive')
    for method in ['contact','reference']:
        keys=[k for k in old if k.startswith(method+'/')]
        assert len(keys)==192
        print(method,sum(old[k]==new[k] for k in keys),'of 192 identical PNGs')
