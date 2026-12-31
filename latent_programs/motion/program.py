"""Program a stable node in a quantized 3D scene and render from new cameras."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from .anchor import unpack


@dataclass(frozen=True)
class Command:
    path: str
    tint: tuple = (0, 0, 0)
    shift: tuple = (0, 0, 0)
    degrees: tuple = (0, 0, 0)


def colors(cloud):
    x = cloud[:, 3].astype(int) * 256 + cloud[:, 4]
    return np.column_stack((x >> 10, (x >> 5) & 31, x & 31))


class Scene:
    """The tree is defined once on the original codes. Edits never change IDs."""

    def __init__(self, cloud):
        self.base = cloud.copy()
        self.features = np.column_stack([cloud[:, :3], 0.4 * colors(cloud)])
        self.paths = {"": np.arange(len(cloud))}

    def children(self, path):
        ids = self.paths[path]
        if len(ids) < 2:
            raise ValueError("leaf has no children")
        if path + "0" not in self.paths:
            features = self.features[ids]
            axis = features.var(0).argmax()
            ranked = ids[np.argsort(features[:, axis], kind="stable")]
            self.paths[path + "0"], self.paths[path + "1"] = np.array_split(ranked, 2)
        return path + "0", path + "1"

    def select(self, path):
        if path.startswith("!"):
            point, budget = unpack(path)
            if budget > len(self.base):
                raise ValueError("too many samples")
            delta = self.base[:, :3].astype(int) - point
            return np.argsort((delta * delta).sum(1), kind="stable")[:budget]
        if path.startswith("@"):
            anchor, budget = map(int, path[1:].split("/"))
            if not 0 <= anchor < len(self.base) or not 1 <= budget <= len(self.base):
                raise ValueError("invalid anchor or budget")
            xyz = self.base[:, :3].astype(int)
            return np.argsort(((xyz - xyz[anchor]) ** 2).sum(1), kind="stable")[:budget]
        node = ""
        for bit in path:
            if bit not in "01":
                raise ValueError("expected binary path")
            self.children(node)
            node += bit
        return self.paths[node]

    def pick(self, origin, radius, camera, xy, sector=0, budget=64):
        if budget < 1:
            raise ValueError("need positive budget")
        pts = origin + (self.base[:, :3].astype("f") - 127.5) * (radius / 128)
        uv, z = camera.project(pts)
        valid = (self.base[:, 5] >> 5 == sector) & (z > 0)
        if not valid.any():
            raise ValueError("empty reference view")
        anchor = np.where(valid, np.linalg.norm(uv - xy, axis=1), np.inf).argmin()
        node = ""
        while len(self.paths[node]) > budget:
            a, b = self.children(node)
            node = a if anchor in self.paths[a] else b
        return node, int(anchor), pts[anchor]

    def execute(self, commands):
        result = self.base.copy()
        for cmd in commands:
            ids = self.select(cmd.path)
            xyz = result[ids, :3].astype(float)
            center = xyz.mean(0)
            rot = Rotation.from_euler("xyz", cmd.degrees, degrees=True)
            new = np.rint(rot.apply(xyz - center) + center + cmd.shift)
            if np.any((new < 0) | (new > 255)) or not np.isfinite(new).all():
                raise ValueError("transform leaves the scene lattice")
            result[ids, :3] = new
            rgb = np.rint(colors(result[ids]) + cmd.tint).clip(0, 31).astype(int)
            packed = rgb @ [1024, 32, 1]
            result[ids, 3] = packed >> 8
            result[ids, 4] = packed & 255
        return result
