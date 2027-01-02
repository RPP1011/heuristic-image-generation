"""A seat as named parameters in centimetres. One hand-written rule expands them into the repo's scene program.
No training, no photo, no stored outline. Usage: python3 seat.py latent.json out.png [--patch edit.json] [--scene scene.json]"""
import argparse, json, os, sys
import cv2, numpy as np
R = os.environ.get("LATENT_PROGRAMS", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, R)
MATERIAL = {"oak": ([176, 126, 78], .9), "walnut": ([104, 70, 48], .9), "painted": ([70, 116, 124], .25),
            "steel": ([128, 134, 140], .15), "linen": ([196, 184, 160], .8), "rust": ([178, 88, 58], .7)}
LIGHT = np.array([-.45, .8, -.55]); LIGHT = LIGHT / np.linalg.norm(LIGHT)
DEFAULT = {"room": {"wall": [214, 208, 196], "floor": [150, 126, 104]}, "camera": {"height": 135, "distance": 330, "zoom": 1.0},
  "seat": {"width": 46, "depth": 44, "height": 45, "thickness": 5},
  "back": {"height": 46, "lean_deg": 9, "slats": 4, "rail": 7},
  "legs": {"thickness": 4, "splay_deg": 4}, "arms": {"height": 0},
  "material": {"frame": "oak", "seat": "linen"}, "turn_deg": 32}

def quad(x0, x1, z0, z1, y): return np.array([[x0, y, z0], [x1, y, z0], [x1, y, z1], [x0, y, z1]], float)

def parts(s):
    """The rule: what a seat is. Every part is placed relative to the seat, so nothing is stored per chair."""
    S, B, L, A, M = s["seat"], s["back"], s["legs"], s["arms"], s["material"]
    w, d, h, t = S["width"] / 2, S["depth"] / 2, S["height"], S["thickness"]; k = L["thickness"]; out = []
    run = np.tan(np.radians(L["splay_deg"])) * (h - t)
    for name, sx, sz in (("leg_front_left", -1, -1), ("leg_front_right", 1, -1), ("leg_back_left", -1, 1), ("leg_back_right", 1, 1)):
        x, z = sx * (w - k / 2 - 1), sz * (d - k / 2 - 1)
        top, foot = quad(x - k / 2, x + k / 2, z - k / 2, z + k / 2, h - t), quad(x - k / 2, x + k / 2, z - k / 2, z + k / 2, 0) + [sx * run, 0, sz * run]
        out.append((name, foot, top, M["frame"]))
    out.append(("seat", quad(-w, w, -d, d, h - t), quad(-w, w, -d, d, h), M["seat"]))
    lean = np.tan(np.radians(B["lean_deg"]))
    at = lambda y: d - k + lean * (y - h)                      # depth of the leaning back plane at height y
    def slab(name, x0, x1, y0, y1, thick):
        out.append((name, quad(x0, x1, at(y0), at(y0) + thick, y0), quad(x0, x1, at(y1), at(y1) + thick, y1), M["frame"]))
    if B["height"] > 0:
        top = h + B["height"]; rail = min(B["rail"], B["height"])
        slab("post_left", -w, -w + k, h, top - rail, k); slab("post_right", w - k, w, h, top - rail, k); slab("top_rail", -w, w, top - rail, top, k)
        gap = 2 * (w - k); n = B["slats"]; sw = min(4, gap / (1.6 * max(n, 1)))
        for i in range(n):
            x = -w + k + gap * (i + 1) / (n + 1); slab(f"slat_{i+1}", x - sw / 2, x + sw / 2, h, top - rail, k * .5)
    if A["height"] > 0:
        y = h + A["height"]
        for n_, sx in (("left", -1), ("right", 1)):
            x0, x1 = sorted((sx * w, sx * (w + k + 1))); out.append((f"arm_post_{n_}", quad(x0, x1, -d + 2, -d + 2 + k, h - t), quad(x0, x1, -d + 2, -d + 2 + k, y - 3), M["frame"]))
            out.append((f"arm_{n_}", quad(x0, x1, -d, at(y), y - 3), quad(x0, x1, -d, at(y), y), M["frame"]))
    return out

def view(s):
    c, a = s["camera"], np.radians(s["turn_deg"]); H, D = c["height"], c["distance"]; rot = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    p = np.arctan2(H - 42, D); f = 460 * c["zoom"]
    def cam(P):
        Q = np.atleast_2d(P) @ rot.T; y, z = Q[:, 1] - H, Q[:, 2] + D
        return np.c_[Q[:, 0], y * np.cos(p) + z * np.sin(p), z * np.cos(p) - y * np.sin(p)]
    def px(P): C = cam(P); return np.c_[128 + f * C[:, 0] / C[:, 2], 138 - f * C[:, 1] / C[:, 2]]
    eye = np.array([0, H, -D]) @ rot
    return rot, cam, px, eye

FACE = (("top", [4, 5, 6, 7]), ("bottom", [0, 3, 2, 1]), ("front", [0, 1, 5, 4]), ("right", [1, 2, 6, 5]), ("back", [2, 3, 7, 6]), ("left", [3, 0, 4, 7]))

def expand(s):
    rot, cam, px, eye = view(s); P = parts(s); solids = []; n = 384
    for name, lo, hi, mat in P:
        V = np.vstack([lo, hi]); mid = V.mean(0); faces = []; zb = np.full((n, n), np.inf, "f4")
        for fn, ix in FACE:
            q = V[ix]; N = np.cross(q[1] - q[0], q[3] - q[0]); N = N / np.linalg.norm(N); N = N if N @ (q.mean(0) - mid) > 0 else -N
            if N @ (eye - q.mean(0)) <= 0: continue
            xy = px(q); faces.append((fn, xy, N)); m = np.zeros((n, n), "u1"); cv2.fillPoly(m, [np.rint(xy * n / 256).astype("i4")], 1); yy, xx = np.nonzero(m)
            C = cam(q); A = np.c_[xy * n / 256, np.ones(4)]; co = np.linalg.lstsq(A, 1 / C[:, 2], rcond=None)[0]; zb[yy, xx] = np.minimum(zb[yy, xx], 1 / (np.c_[xx, yy, np.ones(len(xx))] @ co))
        solids.append((name, faces, mat, zb))
    # Draw order from measured overlap in depth, so the order follows the parameters and is never authored.
    m = len(solids); behind = np.zeros((m, m), bool)
    for i in range(m):
        for j in range(i + 1, m):
            b = np.isfinite(solids[i][3]) & np.isfinite(solids[j][3])
            if b.sum() > 2:
                v = (solids[i][3][b] - solids[j][3][b]).sum(); behind[i, j], behind[j, i] = v > 0, v <= 0
    left, order = set(range(m)), []
    while left:
        free = [i for i in left if not any(behind[j, i] for j in left)]; i = min(free or left); order.append(i); left.remove(i)
    W, F = s["room"]["wall"], s["room"]["floor"]; horizon = 104
    g = {"world": {"pivot": [128, 128]}, "seat_object": {"parent": "world", "pivot": [128, 128]}}
    sf = {"wall": {"parent": "world", "depth": 1, "outline": [-1, -1, 257, -1, 257, 257, -1, 257], "tone": {"base": W, "across": [-22, -22, -20], "down": [-10, -12, -14]}},
          "floor": {"parent": "world", "depth": 2, "outline": [-1, horizon, 257, horizon, 257, 257, -1, 257], "tone": {"base": F, "across": [-16, -14, -12], "down": [22, 20, 18]}, "light": {}, "grain": [3, 2.2, 0, 9, 4]}}
    w, d = s["seat"]["width"] / 2, s["seat"]["depth"] / 2; c = px(np.array([[5, 0, 5.]]))[0]; e = px(np.array([[-w, 0, -d], [w, 0, -d], [w, 0, d], [-w, 0, d]], float)); r = np.ptp(e, axis=0) / 2
    sf["floor"]["light"]["under"] = [*c.round(2).tolist(), round(float(r[0] * .62), 2), round(float(r[1] * .75), 2)]; sf["floor"]["tone"]["under"] = [-62, -54, -46]
    for name, lo, *_ in P:
        if name.startswith("leg"): q = px(lo.mean(0)[None])[0]; sf["floor"]["light"]["at_" + name] = [*q.round(2).tolist(), 5, 2.4]; sf["floor"]["tone"]["at_" + name] = [-45, -40, -34]
    depth = 3
    for i in order:
        name, faces, mat, _ = solids[i]; base, gr = MATERIAL[mat]; g[name] = {"parent": "seat_object", "pivot": [128, 128]}
        for fn, xy, N in faces:
            k = .50 + .62 * max(0, N @ (LIGHT @ rot)); col = np.clip(np.array(base) * k, 0, 255)
            E = xy[1] - xy[0]; U = xy[3] - xy[0]; ang = np.degrees(np.arctan2(*(E if np.hypot(*E) > np.hypot(*U) else U)[::-1]))
            sf[f"{name}.{fn}"] = {"parent": name, "depth": depth, "outline": xy.round(3).ravel().tolist(), "tone": {"base": col.round(1).tolist(), "across": (col * .07).round(1).tolist(), "down": (-col * .10).round(1).tolist()}, "grain": [round(6 * gr, 2), .7, round(float(ang), 1), 7 if gr > .85 else 1.2, 11 + len(name)]}; depth += 1
    return {"units": "px at 256 square", "groups": g, "surfaces": sf}

def patched(s, e):
    s = json.loads(json.dumps(s))
    for path, v in e.items():
        o = s; *a, b = path.split("/")
        for q in a: o = o[q]
        if b not in o: raise KeyError(path)
        o[b] = v
    return s
def image(s, size=512):
    from tabby.program import signal
    return signal(expand(s), size=size).round().astype("u1")
if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("latent"); a.add_argument("out"); a.add_argument("--patch"); a.add_argument("--scene"); a.add_argument("--size", type=int, default=768); a = a.parse_args()
    s = json.load(open(a.latent)); s = patched(s, json.load(open(a.patch))) if a.patch else s
    if a.scene: json.dump(expand(s), open(a.scene, "w"), indent=1)
    cv2.imwrite(a.out, image(s, a.size)[..., ::-1])
