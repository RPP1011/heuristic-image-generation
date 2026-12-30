"""Reuse fixed-shape CUDA graphs without changing sampling or the classifier."""

import time
import torch as t
from features import encode, log, sizes, variants
import observe


class Graphs:
    def __init__(self, d):
        self.d = d
        self.cache = {}
        self.pool = t.cuda.graph_pool_handle()

    def compute(self, x):
        return encode(x, self.d, sizes, variants["mid"])

    def run(self, x, d, levels, steps):
        key = tuple(x.shape[1:])
        n = len(x)
        if n < 16:
            return self.compute(x)
        assert n == 16
        if key not in self.cache:
            u = x.clone()
            s = t.cuda.Stream()
            s.wait_stream(t.cuda.current_stream())
            with t.cuda.stream(s):
                for _ in range(2):
                    ref = self.compute(u)
            t.cuda.current_stream().wait_stream(s)
            g = t.cuda.CUDAGraph()
            with t.cuda.graph(g, pool=self.pool):
                out = self.compute(u)
            g.replay()
            diff = int((ref != out).sum())
            log("verified", key, "different", diff)
            assert diff == 0
            self.cache[key] = (u, g, out)
        u, g, out = self.cache[key]
        u.copy_(x)
        g.replay()
        return out.clone()


if __name__ == "__main__":
    import sys
    from source import order

    d = t.load("code.pt", weights_only=True)
    graphs = Graphs(d)
    observe.encode = graphs.run
    if sys.argv[1] == "test":
        x = t.randint(0, 255, (16, 480, 640, 3), device="cuda", dtype=t.uint8)
        for k in range(3):
            x = x.flip(2)
            t.cuda.synchronize()
            s = time.time()
            for _ in range(20):
                v = graphs.run(x, None, None, None)
            t.cuda.synchronize()
            print(320 / (time.time() - s), int((v != graphs.compute(x)).sum()))
    else:
        observe.observe(order[int(sys.argv[1]) :][::-1], "mid", "code.pt", workers=14)
