from pathlib import Path
import gzip,json

def get(root,count):
    return gzip.decompress(b''.join((root/f'part{k}.chunk').read_bytes() for k in range(count)))


def model():
    base=Path('..') if Path('../vector/model').exists() else Path('.')
    return json.loads(get(base/'vector/model',2)), get(base/'surface_parts/model',6)


if __name__=='__main__':
    (parts,credits),tex=model()
    Path('parts.json').write_text(json.dumps(parts,separators=(',',':')))
    Path('credits.json').write_text(json.dumps(credits))
    Path('textures.json').write_bytes(tex)
