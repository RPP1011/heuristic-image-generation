"""Derive source attribution lookup and a small full-resolution example."""
from draw import *
from plan import save
def main():
    selected=read('selected')
    keep={i for blocks in selected.values() for ids in blocks for i in ids}
    refs={a['id']:a['image_id'] for entries in read('groups').values() for g in entries for a in g['rows'] if a['id'] in keep}
    assert set(refs)==keep
    save('contributors',refs)
    db=model();archive=get_db()
    rows=read('holdout')
    with zipfile.ZipFile('examples.zip','w') as z:
        for i in [0,1,79]:
            for mode in ['motif','press']:
                p=program(db,archive,rows[i]['text'],rows[i]['seeds'][0],mode)
                path=Path(f'example-{i}-{mode}.png')
                write(db,archive,p,path)
                assert path.read_bytes()==Path('fresh',mode,f'{i:02d}-0.png').read_bytes()
                for f in (path,path.with_suffix('.json')):z.write(f,compress_type=zipfile.ZIP_DEFLATED)
    print('VERIFIED',Path('examples.zip').stat().st_size)
if __name__=='__main__':main()
