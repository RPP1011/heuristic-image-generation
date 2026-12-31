"""Dispatch registered surfaces in a clean copy of the original CPU runtime."""
from pathlib import Path
from zipfile import ZipFile
with ZipFile('../vista65/kit.zip') as z:
    s=z.read('stream.py').decode()
needle='    t,d=masks(lib,p)'
assert s.count(needle)==1
s=s.replace(needle,"""    if 'tree' in p:
        from tessera import decode
        return decode(lib,p)
    if 'fusion' in p:
        from alloy import form as synthesize
        return synthesize(lib,p)
"""+needle)
old='    return cv.warpAffine(data,matrix,(W,H)),cv.warpAffine(matte,matrix,(W,H))'
assert s.count(old)==1
s=s.replace(old,"""    import hashlib
    alpha=cv.warpAffine(matte,matrix,(W,H))
    p['alpha71']=hashlib.sha256(alpha.tobytes()).hexdigest()
    return cv.warpAffine(data,matrix,(W,H)),alpha""")
s=s.replace("self.lib=Bank()", """if getattr(self,'trees_only',False):
            from tessera import Forest
            self.lib=Forest()
        else:self.lib=Bank()""")
s=s.replace("    p.update(best[1])","    p.update(best[1])\n    if hasattr(bank,'attach'):bank.attach(p)")
import os
s=s.replace("fine,mid=np.sqrt", "fine,mid=p['tree']['rms'] if 'tree' in p else np.sqrt")
tmp=Path('runtime/.stream-'+str(os.getpid()))
tmp.write_text(s)
tmp.replace('runtime/stream.py')
