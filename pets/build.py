"""Pack the measured pixels and programs into an offline comparison viewer."""
import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

from common import REPO
from contour import render, predict
from grammar import expand


def png(image):
    buf = io.BytesIO()
    Image.fromarray(image).save(buf, format='PNG')
    return 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode()


def main():
    panel = dict(np.load('panel.npz'))
    examples = json.loads(Path('examples.json').read_text())
    rules = json.loads((REPO / 'shoe_grammar/grammar.json').read_text())
    shoe = np.load(REPO / 'surface/join.npz')
    hard = []
    for i, sample in enumerate(examples):
        disks = [d for node in sample['nodes'] for d in expand(node, rules)]
        hard.append(render(disks))
        sample['disks'] = len(disks)
        for key in ('detail', 'center', 'shoe', 'seam', 'single'):
            sample[key] = png(panel[key][i])
        mask = panel['mask'][i]
        w = panel['weight'][i, :, :, None] / 255.
        field = w * [0, 99, 95] + (1 - w) * [241, 156, 74]
        sample['map'] = png(np.where(mask[:, :, None], field, 255).astype('uint8'))
        sample['mask'] = png(np.where(mask, 43, 255).astype('uint8'))
    reconstructed = predict(np.stack(hard), shoe['tree']) >= shoe['t']
    assert np.array_equal(reconstructed, panel['mask'])
    info = json.loads(Path('pooled.json').read_text())
    sheet = np.array(Image.open('pooled.png'))
    pooled = []
    for i, (pair, names) in enumerate(zip(info['first_pairs'], info['sources'])):
        y, x = divmod(i, 8)
        pic = sheet[y*64:y*64+64, x*64:x*64+64]
        pooled.append(dict(img=png(pic), label=' + '.join(['Cat', 'Dog'][n] for n in pair),
                           names=names))
    payload = json.dumps(dict(examples=examples, pooled=pooled), separators=(',', ':')).replace('<', r'\u003c')
    Path('pet_gallery.html').write_text(Path('viewer.html.in').read_text().replace('/*DATA*/', payload))


if __name__ == '__main__':
    main()
