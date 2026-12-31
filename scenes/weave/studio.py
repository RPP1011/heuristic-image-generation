"""Generate an offline patch inspector for a single render."""
from weave import *
import base64
def make(plan,out):
    ids=[v['image'] for v in plan['sources']]
    g=guide(image(ids[0]),plan['resolution'],plan['seed'])
    donors=[image(i) for i in ids[1:]]
    flat=zoom(palette(g,donors,plan['color']),1024)
    def blob(b):return 'data:image/png;base64,'+base64.b64encode(b).decode()
    doc=dict(plan=plan,photos=[blob(encode(image(i))) for i in ids],flat=blob(encode(flat)),render=blob(out.read_bytes()))
    text=Path(__file__).with_name('studio.html').read_text()
    out.with_suffix('.html').write_text(text.replace('/*DATA*/null',json.dumps(doc,separators=(',',':')).replace('<',r'\u003c')))
