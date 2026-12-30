"""Build a standalone CPU generator."""
import json,sys
from pathlib import Path
from build import read,engine

def main():
    bank=read('base')
    bank.update(read('words'))
    bank['parts']=json.loads(Path('../assembly/parts.json').read_text())
    bank['extra']=read('extra')
    program=Path('node.cjs.in').read_text()
    program=program.replace('/*ENGINE*/',engine())
    program=program.replace('/*MODEL*/',json.dumps(bank,separators=(',',':')))
    Path('draw.cjs').write_text(program)
if __name__=='__main__':main()
