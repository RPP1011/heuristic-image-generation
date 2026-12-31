"""Check the three offline runs in replay.zip."""
import subprocess,sys,hashlib,json
from pathlib import Path
def main():
    for name,digest in json.loads(Path('expected.json').read_text()).items():
        path=Path(name+'.png')
        subprocess.run([sys.executable,'draw.py','--offline','--replay','program.json','--mode',name,'--out',str(path)]+(['--studio'] if name=='weave' else []),check=True)
        assert hashlib.sha256(path.read_bytes()).hexdigest()==digest,name
    print('VERIFIED')
if __name__=='__main__':main()
