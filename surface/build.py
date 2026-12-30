from pathlib import Path
import json

def build():
    root=Path(__file__).resolve().parent
    def read(name):return (root/name).read_text()
    # A checkout includes the complete demo. Use its embedded fields until a
    # local training run supplies a new asset file.
    if (root/'studio.json').exists():
        data=read('studio.json')
    else:
        data=read('shoe_studio.html').split('const db=')[1].split(';\n',1)[0]
    assert len(json.loads(data)['examples'])==48
    script='const db='+data+';\n'+read('renderer.js')+'\n'+read('app.js')
    (root/'shoe_studio.html').write_text(read('studio.html.in').replace('__SCRIPT__',script))

if __name__=='__main__':build()
