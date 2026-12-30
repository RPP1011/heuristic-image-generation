"""Portable inspection page with the actual renders, caption plans and attribution."""
from pathlib import Path
import json
import base64


def main():
    keys = ['prompts','plans','run','sources','scores','studio_ids','dictionary','summary']
    data = {k:json.loads(Path(k+'.json').read_text()) for k in keys}
    style = []
    for f in sorted(Path('sheets').glob('*.webp')):
        raw = base64.b64encode(f.read_bytes()).decode()
        style.append('.g'+f.stem+'{background-image:url(data:image/webp;base64,'+raw+')}')
    assert len(style)==16
    d = json.dumps(data,separators=(',',':')).replace('<',r'\u003c')
    content = Path('viewer.html.in').read_text().replace('/*sheets*/',''.join(style)).replace('/*results*/',d)
    Path('scene_study.html').write_text(content)


if __name__ == '__main__':
    main()
