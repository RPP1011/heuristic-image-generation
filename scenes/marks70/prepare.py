"""Insert one surface dispatch in a fresh copy of the original CPU runtime."""
from pathlib import Path
from zipfile import ZipFile
with ZipFile('../vista65/kit.zip') as z:
    s=z.read('stream.py').decode()
needle="    y=artwork(lib,p['donors'][1],p['ink'])"
assert s.count(needle)==1
s=s.replace(needle,"""    if 'marks' in p:
        from marks import decode
        y=decode(lib,p)
    else:
    """+needle)
old='    return cv.warpAffine(data,matrix,(W,H)),cv.warpAffine(matte,matrix,(W,H))'
assert s.count(old)==1
s=s.replace(old,"""    import hashlib
    alpha=cv.warpAffine(matte,matrix,(W,H))
    p['alpha70']=hashlib.sha256(alpha.tobytes()).hexdigest()
    return cv.warpAffine(data,matrix,(W,H)),alpha""")
import os
tmp=Path('runtime/.stream-'+str(os.getpid()))
tmp.write_text(s)
tmp.replace('runtime/stream.py')
