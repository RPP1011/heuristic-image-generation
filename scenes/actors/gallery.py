"""Fetch the train photos used by the foreground and fabric libraries for an external audit."""
import json,hashlib,sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
sys.path[:0]=['../forms','..']
from fit import download,ROOT

def main():
    bank={}
    for f in ['actor_credits.json','credits.json','source_info.json','../support/supports.json']:
        data=json.loads(Path(f).read_text())
        if f=='../support/supports.json':data=data['credits']
        for r in data.values():
            k=r['image_id']
            if k in bank:assert bank[k]['sha256']==r['sha256']
            bank[k]=dict(file_name=r['image'],sha256=r['sha256'])
    def check(k):
        im=bank[k]
        path=ROOT/im['file_name']
        return download(dict(im=im)) and hashlib.sha256(path.read_bytes()).hexdigest()==im['sha256']
    ids=sorted(bank)
    with ThreadPoolExecutor(8) as ex:
        kept=[k for k,ok in zip(ids,ex.map(check,ids)) if ok]
    print('photos',len(kept),'of',len(ids))
    assert len(kept)>1000
    Path('gallery.json').write_text(json.dumps(kept)+'\n')

if __name__=='__main__':main()
