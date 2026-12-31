"""Dispatch registered surfaces in a clean copy of the original CPU runtime."""
from pathlib import Path
from zipfile import ZipFile
with ZipFile('../vista65/kit.zip') as z:
    s=z.read('stream.py').decode()
needle='    t,d=masks(lib,p)'
assert s.count(needle)==1
s=s.replace(needle,"""    if 'fusion' in p:
        from alloy import form as synthesize
        return synthesize(lib,p)
"""+needle)
old='    return cv.warpAffine(data,matrix,(W,H)),cv.warpAffine(matte,matrix,(W,H))'
assert s.count(old)==1
s=s.replace(old,"""    import hashlib
    alpha=cv.warpAffine(matte,matrix,(W,H))
    p['alpha71']=hashlib.sha256(alpha.tobytes()).hexdigest()
    return cv.warpAffine(data,matrix,(W,H)),alpha""")
import os
tmp=Path('runtime/.stream-'+str(os.getpid()))
tmp.write_text(s)
tmp.replace('runtime/stream.py')

# Pass context separately to the actor selector. Keep literal slot parsing unchanged.
with ZipFile('../vista65/kit.zip') as z:
    for filename,old,new in [
        ('gesture.py','atlas().select(text,prop,',"atlas().select(getattr(self,'action79',text),prop,")]:
        s=z.read(filename).decode()
        assert s.count(old)==1
        s+="""
_plain_prop=prop_layer
def prop_layer(lib,q):
    image,mask,x,y=_plain_prop(lib,q)
    if 'transform86' not in q:return image,mask,x,y
    from contact86 import warp
    return warp(q,image,mask)
_base_figure=figure
def figure(img,r,front=None):
    if 'style80' in r:
        from tailor import draw_figure
        return draw_figure(img,r,front)
    return _base_figure(img,r,front)
"""
        tmp=Path('runtime/.'+filename+str(os.getpid()))
        tmp.write_text(s.replace(old,new))
        tmp.replace('runtime/'+filename)

# Every renderer calls scenery.paint before drawing foreground layers.
with ZipFile('../vista65/kit.zip') as z:
    s=z.read('scenery.py').decode()
    token='def paint(plan):'
    assert s.count(token)==1
    s=s.replace(token,token+"""
    if plan.get('backdrop') and not plan.get('plain84'):
        if plan['backdrop'].get('joint'):
            from pigment import background
            return background(plan)
        from atmosphere import background
        return background(plan)""")
    tmp=Path('runtime/.scenery-'+str(os.getpid()))
    tmp.write_text(s)
    tmp.replace('runtime/scenery.py')
