"""Encode original JPEGs once and reuse the learned representations for all solver trials."""

import sys, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
import numpy as np
from source import order, shards, split
from photos import read, decode, rectangle
from features import t, log, encode, variants, sizes

out = Path("bank")
out.mkdir(exist_ok=True)


def work(item, size):
    j, buf, y = item
    return j, rectangle(decode(buf), size), y


def chunks(i, size, workers):
    with ThreadPoolExecutor(workers) as pool:
        g = read(i)
        more = True
        while more:
            pending = []
            for _ in range(384):
                a = next(g, None)
                if a is None:
                    more = False
                    break
                pending.append(pool.submit(work, a, size))
            for f in pending:
                yield f.result()


def files(i, size, workers):
    groups = defaultdict(list)
    for j, img, y in chunks(i, size, workers):
        groups[img.shape].append((j, img, y))
        if len(groups[img.shape]) >= 64:
            z = groups.pop(img.shape)
            yield pack(z)
    for z in groups.values():
        yield pack(z)


def pack(z):
    j, x, y = zip(*z)
    return list(j), np.stack(x), np.array(y, dtype=np.int32)


def prefetch(generator):
    import queue, threading

    q = queue.Queue(maxsize=20)

    def feed():
        try:
            for it in generator:
                q.put(it)
        except BaseException as e:
            q.put(e)
        q.put(None)

    threading.Thread(target=feed, daemon=True).start()
    while True:
        v = q.get()
        if v is None:
            break
        if isinstance(v, BaseException):
            raise v
        yield v


def observe(ids, key, bank, workers=22):
    d = t.load(bank, weights_only=True, map_location="cuda")
    steps = variants[key]
    bs = {
        "dense": 8,
        "mid": 16,
        "balanced": 16,
        "fast": 32,
        "fast2": 32,
        "skip": 32,
    }.get(key, 32)
    levels = sizes[-len(steps) :]
    dsize = len(d["mu"]) * 241
    start = time.time()
    n = 0
    for j, i in enumerate(ids):
        marker = out / f"{i}.ok"
        if marker.exists():
            assert marker.read_text() == key
            continue
        data = t.empty(shards[i][1], dsize, dtype=t.int8, device="cuda")
        y = np.full(len(data), -1, dtype=np.int32)
        for ix, x, labels in prefetch(files(i, levels[0], workers)):
            im = t.as_tensor(x, device="cuda")
            for a in range(0, len(x), bs):
                feat = encode(im[a : a + bs], d, levels, steps)
                data[ix[a : a + bs]] = feat
            y[ix] = labels
        assert y.min() >= 0 and y.max() < 1000
        assert data.float().norm(dim=1).min() > 1.0
        if i < 310:
            u = t.as_tensor(split(i)[0], device="cuda")
            np.save(out / f"{i}s.npy", data[u].sum(0, dtype=t.int32).cpu().numpy())
        np.save(out / f"{i}y.npy", y)
        np.save(out / f"{i}x.npy", data.cpu().numpy())
        marker.write_text(key)
        n += len(y)
        log("observed", j + 1, i, n, round(n / (time.time() - start), 2))
        del data


if __name__ == "__main__":
    key = sys.argv[1]
    observe(order if sys.argv[2] == "train" else list(range(310, 324)), key, "code.pt")
