"""Add opt-in shape and pigment operations to the extracted Stream renderer."""
from pathlib import Path
s=Path('runtime/stream.py')
v=s.read_text()
if 'from contour_ops import shape' not in v:
    a='    if method in (\'donor\',\'selected\',\'quality\'):return y,d,0.'
    b="    return np.clip(raw,0,255).astype('f'),inside.astype('f')"
    assert v.count(a)==v.count(b)==1
    v=v.replace(a,"""    if 'prototype' in p:
        from contour_ops import shape
        return shape(p,d,y)
    if p.get('unwarped'):return y,d,0.
"""+a).replace(b,"""    if 'prototype' in p:
        p['ratio']=p['prototype']['ratio']
        if p.get('detail'):
            from contour_ops import detail
            raw=detail(raw,inside,p['detail'])
"""+b)
    s.write_text(v)
if "p['initial_view']" not in v:
    old="    views=bank.db[p['kind']]"
    assert v.count(old)==1
    s.write_text(v.replace(old,"    p['initial_view']=p['view']\n"+old))
