"""Fit every hand guide and verify a parent edit via the reconstruction skill."""

import json
from concurrent.futures import ProcessPoolExecutor

from .sources import CACHE, ROSTER, RUN, load_skill

EDIT = {
    "bird": "head",
    "giraffe": "head",
    "airplane": "wing",
    "clock": "dial",
    "pizza": "cheese",
    "laptop": "display",
}


def fit(job):
    kind, k = job
    skill = load_skill()
    ref, bounds = skill.reference(CACHE / f"{k}.jpg")
    scene = skill.read(RUN / "guides" / f"{k}.json")
    folder = RUN / "teachers" / str(k)
    folder.mkdir(exist_ok=True, parents=True)
    patch = folder / "edit.patch.json"
    skill.save(patch, {f"groups/{EDIT[kind]}/shift": [-8, 4]})
    skill.reconstruct(folder, scene, ref, bounds, patch)
    return k, skill.read(folder / "report.json")


if __name__ == "__main__":
    jobs = [(kind, k) for kind, items in ROSTER.items() for k in items]
    with ProcessPoolExecutor(3) as pool:
        report = dict(pool.map(fit, jobs))
    (RUN / "teachers.json").write_text(json.dumps(report, indent=2) + "\n")
    print("Verified", len(report), "latents")
