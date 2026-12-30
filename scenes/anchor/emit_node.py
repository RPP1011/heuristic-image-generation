"""Build a standalone CPU generator."""
import json,sys
from pathlib import Path
from build import read,engine,cat
import gzip

def main():
    bank=read('base')
    bank.update(read('words'))
    bank['parts']=json.loads(Path('../assembly/parts.json').read_text())
    bank['extra']=read('extra')
    bank['poses']=json.loads(Path('../clay/poses.json').read_text())
    bank['rules']=json.loads(Path('../grip/rules.json').read_text())
    bank['outlines']=json.loads(gzip.decompress(cat('../grip/outlines')))
    bank['atlas']=json.loads(gzip.decompress(cat('../ink/atlas')))
    bank['layout']=json.loads(Path('../syntax/layout.json').read_text())
    bank['fields']=json.loads(gzip.decompress(cat('../fusion/fields')))
    bank['regions']=json.loads(gzip.decompress(cat('../inlay/regions')))
    bank['surfaces']=json.loads(gzip.decompress(Path('surfaces.json.gz').read_bytes()))
    bank['groups']=json.loads(Path('../gather/groups.json').read_text())
    bank['places']=json.loads(gzip.decompress(cat('../habitat/plates')))
    assert len(bank['atlas'])==345
    assert len(bank['outlines'])==len(bank['poses'])==2400
    program=Path('node.cjs.in').read_text()
    program=program.replace('/*ENGINE*/',engine())
    program=program.replace('/*MODEL*/',json.dumps(bank,separators=(',',':')))
    Path('draw.cjs').write_text(program)
if __name__=='__main__':main()
