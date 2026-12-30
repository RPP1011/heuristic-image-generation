"""28x28 conditional sampler. Run 'python generate.py' beside fashion.npz.
Only NumPy and Pillow are needed for generation. No training photos are loaded.
"""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
NAMES = ['T-shirt', 'Trouser', 'Pullover', 'Dress', 'Coat', 'Sandal',
         'Shirt', 'Sneaker', 'Bag', 'Ankle boot']


def pixel_features(fields):
    """Predict a pixel from signed distance, local brightness and neighbors."""
    distance, gray = fields.transpose(1, 0, 2, 3)
    p = np.pad(distance, ((0,0),(1,1),(1,1)), mode='edge')
    up, down = p[:, :-2, 1:-1], p[:, 2:, 1:-1]
    left, right = p[:, 1:-1, :-2], p[:, 1:-1, 2:]
    bend = (up + down + left + right) / 4 - distance
    slope = np.hypot(up-down, left-right) / 2
    mask = np.clip(distance * 2.2 + .5, 0, 1)
    light = np.clip(gray, 0, 1)
    features = [np.ones_like(gray), light, distance, bend, slope, mask,
                mask*light, mask*light**2, mask*bend, mask*slope]
    # Piecewise linear responses around the boundary. All weights are fitted.
    for knot in [-.5, -.25, 0., .25, .5]:
        ramp = np.maximum(distance - knot, 0)
        features.extend([ramp, ramp*light, ramp*bend, ramp*slope])
    return np.stack(features, axis=-1)


def draw(model, n, seed=0, temperature=1.):
    """Sample one style, then independent Gaussian coordinates per output."""
    rng = np.random.default_rng(seed)
    component = rng.choice(len(model['prob']), size=n, p=model['prob'])
    z = rng.standard_normal((n, model['basis'].shape[1])).astype('f')
    fields = model['mean'][component].astype('f')
    for k in np.unique(component):
        selected = component == k
        fields[selected] += temperature * (z[selected] @ model['basis'][k].astype('f'))
    if fields.shape[1] == 784:
        return np.clip(fields.reshape(n,28,28), 0, 1)
    fields = fields.reshape(n,2,28,28)
    return np.clip(pixel_features(fields) @ model['decoder'], 0, 1)


def extract(weights, label):
    prefix = f'c{label}_'
    return {k[len(prefix):]: weights[k] for k in weights if k.startswith(prefix)}


def grid(weights, labels, count, seed, temperature, scale=4):
    rows = [draw(extract(weights, i), count, seed + 1009*i, temperature) for i in labels]
    matrix = np.pad(np.stack(rows), ((0,0),(0,0),(2,2),(2,2)))
    pixels = matrix.transpose(0,2,1,3).reshape(32*len(rows),32*count)
    image = Image.fromarray(np.rint(255*pixels).astype('uint8'))
    return image.resize((image.width*scale, image.height*scale), Image.Resampling.NEAREST)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--model', type=Path, default=HERE/'fashion.npz')
    cli.add_argument('--label', type=int, choices=range(10), help=str(dict(enumerate(NAMES))))
    cli.add_argument('--count', type=int, default=10)
    cli.add_argument('--temperature', type=float, default=1.)
    cli.add_argument('--seed', type=int, default=123)
    cli.add_argument('--out', type=Path, default=Path('samples.png'))
    args = cli.parse_args()
    labels = range(10) if args.label is None else [args.label]
    with np.load(args.model) as archive:
        grid(archive, labels, args.count, args.seed, args.temperature).save(args.out)
    print(args.out)
