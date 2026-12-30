"""A small, entirely CPU, exemplar-based scene generator. Arrays use BGR."""
import argparse
from collections import defaultdict
from functools import lru_cache
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from fit import read, BANK
from language import COLORS, parse

cv.setNumThreads(1)
S = 128
Y, X = np.mgrid[:S, :S].astype('f')


def resize(a, size):
    return cv.resize(a, size, interpolation=cv.INTER_LINEAR)


def blur(a, radius):
    return cv.GaussianBlur(a, (0, 0), radius)


def transport(m, other):
    """Match cumulative row/column masses, then adjust along the outline normal."""
    def rank(a, b, axis):
        def cdf(v):
            p = v.sum(axis) + 2
            return (p.cumsum() - .5*p) / p.sum()
        return np.interp(cdf(a), cdf(b), np.arange(S)).astype('f')
    def sdf(v):
        v = (v > .5).astype('uint8')
        return blur(cv.distanceTransform(v, cv.DIST_L2, 5) -
                    cv.distanceTransform(1-v, cv.DIST_L2, 5), 2)
    x = X + .72*(rank(m, other, 0)[None, :] - X)
    y = Y + .72*(rank(m, other, 1)[:, None] - Y)
    a, b = sdf(m), sdf(other)
    delta = np.clip(a - cv.remap(b, x, y, cv.INTER_LINEAR), -9, 9)
    dx = cv.Sobel(a, -1, 1, 0, scale=.125)
    dy = cv.Sobel(a, -1, 0, 1, scale=.125)
    return x + blur(delta*dx, 4), y + blur(delta*dy, 4)


def tint(img, mask, color):
    if not color:
        return img
    # Preserve lighting variation and highlights when changing the material.
    base = np.array(COLORS[color][::-1], 'f')
    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    samples = gray[mask > .5]
    mid = np.median(samples)
    z = ((gray-mid) / max(28., float(samples.std())))[:, :, None]
    low = np.clip(1 + .30*z, .14, 1)
    high = np.clip(.21*z, 0, .86)
    return np.clip(base*low + (255-base)*high + (img-gray[:, :, None])*.085, 0, 255)


def layout(scene):
    n, d = len(scene['objects']), scene['direction']
    if n == 1:
        return [(.5, .51, .76, .76)]
    if n == 2:
        if d in ('above', 'below'):
            cells = [(.5, .255, .65, .405), (.5, .745, .65, .405)]
        else:
            cells = [(.256, .505, .415, .62), (.744, .505, .415, .62)]
        return cells[::-1] if d in ('below', 'right') else cells
    if n == 3:
        return [(.19, .5, .28, .50), (.50, .5, .28, .50), (.81, .5, .28, .50)]
    return [(x, y, .39, .39) for y in (.266, .734) for x in (.266, .734)]


def backdrop(bands, bg, side, rng):
    if bg:
        tones = np.array(COLORS[bg][::-1], 'f') * np.array([[1.08], [1.], [.87]], 'f')
    else:
        tones = .46 * np.mean(bands, axis=0).astype('f') + .54 * np.array(
            [[231, 237, 239], [252, 253, 255], [195, 205, 211]], 'f')
    y, x = np.mgrid[:96, :96].astype('f') / 95
    field = cv.resize(tones[:, None, :], (96, 96), interpolation=cv.INTER_CUBIC)
    light = 12 - 31*((x-.36)**2 + (y-.3)**2)
    for k, scale in [(4, 4), (10, 1.8), (24, .6)]:
        light += cv.resize(rng.normal(0, scale, (k, k)).astype('f'), (96, 96), interpolation=cv.INTER_CUBIC)
    return resize(field + light[:, :, None], (side, side))


class Generator:
    def __init__(self):
        self.records = json.loads((BANK/'model.json').read_text())
        self.groups = defaultdict(list)
        for i, r in enumerate(self.records):
            self.groups[r['name']].append(i)

    @lru_cache(maxsize=112)
    def layer(self, i):
        image, mask, box = read(self.records[i])
        image, mask = image[box].copy(), mask[box].copy()
        h, w = mask.shape
        # Fill background using nearest foreground texture before resampling.
        interior = cv.erode(mask, np.ones((3, 3), np.uint8))
        if interior.sum() < mask.sum()*.5:
            interior = mask
        _, labels = cv.distanceTransformWithLabels(
            255-interior, cv.DIST_L2, 5, labelType=cv.DIST_LABEL_PIXEL)
        texture = image[interior > 0][labels - 1]
        small = resize(mask, (S, S)).astype('f') / 255
        return texture, mask, small, w / h

    def synthesize(self, i, j, cell, side, color, control):
        a, m, low, ratio = self.layer(i)
        b, _, other, ratio2 = self.layer(j)
        x, y, cw, ch = cell
        mix = 0. if control else .28
        ratio = ratio**(1-mix) * ratio2**mix
        w = round(side*min(cw, ch*ratio))
        h = round(side*min(ch, cw/ratio))
        size = max(3, w), max(3, h)
        src = resize(a, size).astype('f')
        alpha = resize(m, size).astype('f') / 255.
        if not control:
            u, v = transport(low, other)
            def sample(image, dx, dy):
                return cv.remap(image, resize(dx, size), resize(dy, size),
                                cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
            px = (X+.5 - mix*(u-X))*(size[0]/S) - .5
            py = (Y+.5 - mix*(v-Y))*(size[1]/S) - .5
            src = sample(src, px, py)
            alpha = sample(alpha, px, py)
            # Inject low-frequency color from the second donor. Retain
            # high frequencies from the first to avoid double contours.
            pigment = blur(resize(b, (S, S)).astype('f'), 5)
            pigment = sample(pigment, X+(1-mix)*(u-X), Y+(1-mix)*(v-Y))
            local = resize(blur(resize(src, (S, S)), 5), size)
            src = np.clip(src + mix*(pigment-local), 0, 255)
        alpha = blur(alpha, max(.55, side/1200))
        layer = tint(src, alpha, color)
        left, top = round(x*side-size[0]/2), round(y*side-size[1]/2)
        return layer, alpha, left, top

    def render(self, prompt, seed, side=1024, control=False):
        scene = parse(prompt, self.groups)
        return self.compose(scene, seed, side, control)

    def compose(self, scene, seed, side=1024, control=False):
        rng = np.random.default_rng(seed)
        used = set()
        bands = []
        layers, trace = [], []
        for obj, cell in zip(scene['objects'], layout(scene)):
            ids = self.groups[obj['name']]
            choices = [k for k in ids[:32] if k not in used] or list(ids)
            cost = np.array([self.records[k]['distance'] + self.records[k]['cost'] + .004*self.records[k]['rank'] for k in choices])
            p = np.exp(-cost/.068)
            i = int(rng.choice(choices, p=p/p.sum()))
            j = int(rng.choice([k for k in self.records[i]['neighbors'] if k not in used] or
                               [k for k in ids if k != i and k not in used] or [k for k in ids if k != i]))
            used.update([i, j])
            bands.append(self.records[i]['bands'])
            rgb, mask, x, y = self.synthesize(i, j, cell, side, obj['color'], control)
            if len(scene['objects']) in (2, 3) and scene['direction'] not in ('above', 'below'):
                y = round(side*.74) - mask.shape[0]
            if rng.random() < .5:
                rgb, mask = rgb[:, ::-1], mask[:, ::-1]
            h, w = mask.shape
            layers.append((rgb, mask, x, y))
            trace.append(dict(**obj, box=[x, y, w, h], sources=[i] if control else [i, j]))
        canvas = backdrop(bands, scene['background'], side, rng)
        shadow = np.zeros((side, side), 'f')
        for rgb, mask, x, y in layers:
            h, w = mask.shape
            cv.ellipse(shadow, (x+w//2, y+h), (max(2, int(w*.44)), max(3, int(h*.046))),
                       0, 0, 360, .34, -1, cv.LINE_AA)
        canvas *= 1 - resize(blur(resize(shadow, (192, 192)), 2.9), (side, side))[:, :, None]
        for rgb, mask, x, y in layers:
            h, w = mask.shape
            region = canvas[y:y+h, x:x+w]
            region += (rgb - region) * mask[:, :, None]
        return np.clip(canvas, 0, 255).astype('uint8'), trace


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('prompt')
    p.add_argument('--seed', type=int, default=83)
    p.add_argument('--out', default='scene.png')
    p.add_argument('--control', action='store_true')
    args = p.parse_args()
    image, trace = Generator().render(args.prompt, args.seed, control=args.control)
    assert cv.imwrite(args.out, image)
    Path(args.out + '.json').write_text(json.dumps(trace, indent=2))
