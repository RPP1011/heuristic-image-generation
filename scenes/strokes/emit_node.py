"""Standalone CPU renderer. By default it contains no held-out drawing programs."""
import json,sys
from pathlib import Path
from build import read

def main():
    bank=read('base')
    bank.update(read('words'))
    if '--extend' in sys.argv:bank['extra']=read('extra')
    program=Path('node.cjs.in').read_text()
    program=program.replace('/*ENGINE*/',Path('strokes.js').read_text())
    program=program.replace('/*MODEL*/',json.dumps(bank,separators=(',',':')))
    Path('draw.cjs').write_text(program)
if __name__=='__main__':main()
