"""Bundle the local renderer for Node, sharing exactly the studio engine and data."""
from pathlib import Path
from subprocess import run
import sys

def main():
    run([sys.executable,'build.py','--studio-only'],check=True)
    html=Path('binding_studio.html').read_text()
    script=html.split('<script>')[-1]
    core,sep,_=script.partition('const $=id=>')
    assert sep and 'const db=' in core and 'function withRaster(' in core
    node=Path('node.cjs.in').read_text()
    assert node.count('/*ENGINE*/')==1
    Path('draw.cjs').write_text(node.replace('/*ENGINE*/',core))
if __name__=='__main__':main()
