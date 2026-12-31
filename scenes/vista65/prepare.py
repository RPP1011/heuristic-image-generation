"""Add a program-selectable canvas to the unchanged Gesture renderer."""
import zipfile
from pathlib import Path
import textwrap
if not Path('runtime/gesture.py').exists():
    with zipfile.ZipFile('../gesture64/kit.zip') as z:z.extractall('runtime')
s=Path('runtime/scenery.py')
v=s.read_text()
if 'from paintfield import surface' not in v:
    old='    canvas=np.zeros((1024,1024,3),np.uint8)'
    assert v.count(old)==1
    s.write_text(v.replace(old,"""    if 'field' in plan:
        from paintfield import surface
        canvas=surface(plan['field'])
        if plan['night']:
            canvas=rgbbyte(canvas.astype('f')*[.62,.42,.37]+[30,17,11])
        return canvas,ink
"""+old))
