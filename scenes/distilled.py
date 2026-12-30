"""Generate from aggregate modes and a small texture vocabulary with no photo bank at inference."""
import argparse
from collections import defaultdict
from pathlib import Path
import json

from generate import Generator, cv, np, blur, resize, S, X, Y, transport, tint
from examples import PROMPTS

D = 64
P = 16


def descriptor(im):
    # Low-frequency shape of a high-frequency tile, insensitive to scale and offset.
    pooled = im.reshape(-1, 4, 4, 4, 4).mean((2, 4)).reshape(-1, 16)
    centered = pooled - pooled.mean(1, keepdims=True)
    return centered / np.sqrt((centered**2).sum(1, keepdims=True) + 64)


def fuse(group):
    """Keep transitions that coincide with visible structure in the group.

    A multi-scale contrast measure determines local influence. Bound it to
    prevent one mode from degenerating into a single aligned example.
    """
    a = np.stack(group)
    g = a.mean(axis=3)
    importance = []
    for gray in g:
        edge = np.abs(gray - blur(gray, 1.1))
        mid = np.abs(blur(gray, 1.1) - blur(gray, 3.8))
        importance.append(blur(edge + .65*mid, 2.6))
    importance = np.stack(importance)
    contrast = (importance + 2) ** 3
    weights = contrast / contrast.sum(0)
    weights = .27 / len(a) + .73*weights
    low = np.stack([blur(img, 4.) for img in a])
    # Use a common low-pass palette. Synthesize detail at higher frequencies.
    fused = low.mean(0) + 1.40*((a-low)*weights[:, :, :, None]).sum(0)
    return np.clip(fused, 0, 255)


def distill():
    """Fit six local averages per class, each formed from four separate pictures."""
    rng = np.random.default_rng(8829)
    bank = Generator()
    masks, colors, bands, aspects, labels, groups, tiles = [], [], [], [], [], [], []
    fused = []
    for label, ids in sorted(bank.groups.items()):
        def quality(i):
            r = bank.records[i]
            return r['distance'] + r['cost'] + .004*r['rank']
        # Diverse clusters of neighbors. Disjoint source images within a class.
        unused = set(ids)
        for _ in range(6):
            root = min(sorted(unused), key=quality)
            a, _, m, ratio = bank.layer(root)
            def distance(k):
                _, _, b, aspect = bank.layer(k)
                return np.mean((m-b)**2) + .15*np.log(ratio/aspect)**2 + .2*quality(k)
            cluster = [root] + sorted(sorted(unused-{root}), key=distance)[:3]
            unused.difference_update(cluster)
            group, fields, ratios = [], [], []
            for k in cluster:
                img, _, low, aspect = bank.layer(k)
                u, v = transport(m, low) if root != k else (X, Y)
                # Pull neighbors into the mode's coordinate system.
                warped = cv.remap(resize(img, (S, S)), u, v, cv.INTER_LINEAR,
                                  borderMode=cv.BORDER_REPLICATE)
                group.append(resize(warped, (D, D)).astype('f'))
                fields.append(resize(cv.remap(low, u, v, cv.INTER_LINEAR), (D, D)))
                ratios.append(aspect)
            fused.append(fuse(group))
            colors.append(np.mean(group, axis=0))
            masks.append(np.mean(fields, axis=0))
            bands.append(np.mean([bank.records[i]['bands'] for i in cluster], axis=0))
            aspects.append(np.exp(np.mean(np.log(ratios))))
            labels.append(label)
            groups.append(cluster)
        # Only the remaining 16 disjoint photographs contribute texture.
        for k in sorted(unused):
            img, _, low, _ = bank.layer(k)
            g = cv.cvtColor(resize(img, (S, S)), cv.COLOR_BGR2GRAY).astype('f')
            eligible = np.argwhere(cv.erode((low>.5).astype('uint8'), np.ones((P, P), np.uint8)))
            eligible = eligible[((eligible >= P//2) & (eligible < S-P//2)).all(1)]
            if not len(eligible):
                continue
            for y, x in eligible[rng.choice(len(eligible), 3)]:
                patch = g[y-8:y+8, x-8:x+8]
                tiles.append(patch - patch.mean())
    # Merge tiles with similar low-pass structure. No raw tiles are stored.
    tiles = np.stack(tiles)
    desc = descriptor(tiles)
    paired = []
    for start in range(0, len(tiles), 128):
        score = desc[start:start+128] @ desc.T
        score[np.arange(len(score)), np.arange(start, start+len(score))] = -np.inf
        paired.extend(np.argpartition(-score, 2, axis=1)[:, :2])
    texture = .5*tiles + .25*tiles[np.array(paired)].sum(1)
    for target, plates in [('modes.npz', colors), ('fused.npz', fused)]:
        np.savez_compressed(target, labels=labels, groups=groups, rgb=np.uint8(plates),
                        mask=np.uint8(np.stack(masks)*255), aspect=aspects, bands=np.uint8(bands),
                        tiles=np.rint(texture).clip(-127, 127).astype('int8'))
    print(len(colors), 'modes and', len(texture), 'local texture atoms', flush=True)


class Distilled(Generator):
    def __init__(self, path='modes.npz'):
        model = dict(np.load(path, allow_pickle=False))
        self.groups = defaultdict(list)
        self.records = []
        self.model = model
        for i, label in enumerate(model['labels']):
            self.groups[str(label)].append(i)
            self.records.append(dict(cost=0., distance=0., rank=0, bands=model['bands'][i],
                                     neighbors=[k for k in range(i//6*6, i//6*6+6) if i != k]))
        self.tiles = model['tiles'].astype('f')
        self.desc = descriptor(self.tiles)
        self.window = np.outer(np.hanning(P), np.hanning(P)).astype('f')

    def texture(self, image, size):
        # Overlap-add zero-mean detail predicted from nearby structure at each scale.
        small = image
        for stage in (128, 256):
            if stage > 2*max(size):
                break
            small = resize(small, (stage, stage))
            gray = cv.cvtColor(small, cv.COLOR_BGR2GRAY)
            patches = np.lib.stride_tricks.sliding_window_view(gray, (P, P))[::8, ::8]
            n = len(patches)
            patches = patches.reshape(-1, P, P)
            desc = descriptor(patches)
            nearest = (desc @ self.desc.T).argmax(1)
            hit = self.tiles[nearest]
            # Filter each tile independently. Stacking a small batch as channels
            # avoids mixing pixels at tile boundaries.
            response = np.concatenate([chunk - blur(chunk.transpose(1, 2, 0), 1.3).reshape(
                P, P, -1).transpose(2, 0, 1) for chunk in np.array_split(hit, 12)])
            strength = np.clip((patches.std((1, 2))+2)/(hit.std((1, 2))+5), .2, 1.5)
            residual = (response*self.window*strength[:, None, None]).reshape(n, n, P, P)
            texture = np.zeros_like(gray)
            for r in range(P):
                for c in range(P):
                    texture[r:r+8*n:8, c:c+8*n:8] += residual[:, :, r, c]
            small = np.clip(small + texture[:, :, None], 0, 255)
        return resize(small, size)

    def synthesize(self, i, j, cell, side, color, control):
        x, y, cw, ch = cell
        m = self.model
        ratio = m['aspect'][i]**.9 * m['aspect'][j]**.1
        w, h = round(side*min(cw, ch*ratio)), round(side*min(ch, cw/ratio))
        a, b = (resize(m['mask'][k], (S, S)).astype('f')/255 for k in (i, j))
        u, v = transport(a, b)
        px, py = X-.15*(u-X), Y-.15*(v-Y)
        alpha = cv.remap(a, px, py, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
        alpha = resize(np.clip(5*(alpha-.4)+.5, 0, 1), (w, h))
        img = m['rgb'][i].astype('f')
        img = img + .85*(img-blur(img, 2)) + .52*(img-blur(img, 10))
        img = cv.remap(img, resize(px*.5, (D, D)), resize(py*.5, (D, D)),
                       cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
        img += .18*(m['rgb'][j].mean((0, 1))-img.mean((0, 1))).astype('f')
        img = np.clip(img, 0, 255)
        output = resize(img, (w, h)) if control else self.texture(img, (w, h))
        return tint(output, alpha, color), alpha, round(x*side-w/2), round(y*side-h/2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--fused', action='store_true')
    p.add_argument('--fit', action='store_true')
    p.add_argument('--prompt')
    p.add_argument('--seed', type=int, default=331)
    args = p.parse_args()
    if args.fit:
        distill()
    gen = Distilled('fused.npz' if args.fused else 'modes.npz')
    if args.prompt:
        im, trace = gen.render(args.prompt, args.seed)
        assert cv.imwrite('aggregate.png', im)
        print(trace)
        return
    out = []
    for i, prompt in enumerate(PROMPTS):
        a, trace = gen.render(prompt, args.seed+i)
        out.append(cv.resize(a, (352, 352), interpolation=cv.INTER_AREA))
    cv.imwrite('fused.jpg' if args.fused else 'aggregate.jpg', np.vstack([np.hstack(out[i:i+3]) for i in range(0, 9, 3)]),
               [cv.IMWRITE_JPEG_QUALITY, 94])


if __name__ == '__main__':
    main()
