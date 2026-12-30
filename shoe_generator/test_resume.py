from train import *
from tempfile import TemporaryDirectory
from shutil import copytree
with TemporaryDirectory() as tmp:
    path=Path(tmp)/'trial'
    copytree('run',path)
    before=json.loads((path/'history.json').read_text())
    train(path,1)
    after=json.loads((path/'history.json').read_text())
    a=before['history']
    b=after['history']
    assert b[:-1]==a and all(x<=y for x,y in zip(b[-1]['best'],a[-1]['best']))
    for c,file in before["active"].items():
        assert (path/file).read_bytes()==(Path('run')/file).read_bytes()
        if int(c) not in b[-1]['accepted']:assert after['active'][c]==file
    print('Resume verified',len(b))
