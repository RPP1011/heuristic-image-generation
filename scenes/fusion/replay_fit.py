"""Recompute every appearance field using frozen image IDs and source digests."""
from fit import CACHE,encode,fetch
from pathlib import Path
import zipfile,json,gzip
from concurrent.futures import ThreadPoolExecutor
from build import cat

def main():
    CACHE.mkdir(exist_ok=True)
    meta=json.loads(Path('sources.json').read_text())
    checkpoint=json.loads(gzip.decompress(cat('fields')))
    ids={s['instance']:s for views in meta.values() for v in views for s in v['sources']}
    with zipfile.ZipFile('anno.zip') as z:
        ann=json.load(z.open('annotations/instances_train2017.json'))
    names={r['id']:r['name'] for r in ann['categories']}
    images={r['id']:r for r in ann['images']}
    rows={r['id']:dict(r,image=images[r['image_id']]) for r in ann['annotations'] if r['id'] in ids}
    del ann
    assert len(rows)==len(ids)
    def recover(key):
        s=ids[key]
        image=rows[key]['image']
        assert image['id']==s['image'] and image['license']==4
        code=image['flickr_url'].split('/')[-1].split('_')[0]
        meta=CACHE/(code+'.json')
        if not meta.exists():
            author_url,number=s['url'].rstrip('/').rsplit('/',1)
            assert number==code
            meta.write_text(json.dumps(dict(title=s['title'],author_name=s['author'],author_url=author_url)))
        result=fetch(rows[key])
        if result is None:raise RuntimeError('Could not retrieve '+image['file_name'])
        src,ratio,a,x=result
        assert src['sha256']==s['sha256']
        if s['mirror']:a,x=a[:,::-1],x[:,::-1]
        return (dict(src,mirror=s['mirror']),ratio,a,x)
    with ThreadPoolExecutor(8) as pool:
        fields=dict(zip(ids,pool.map(recover,ids)))
    for name,views in meta.items():
        restored=[]
        for v in views:
            group=[s['instance'] for s in v['sources']]
            assert all(names[rows[k]['category_id']]==name for k in group)
            restored.append(encode([fields[i] for i in group]))
        assert restored==checkpoint[name],name
    print('Verified',len(ids),'source files and',sum(map(len,meta.values())),'appearance fields')
if __name__=='__main__':main()
