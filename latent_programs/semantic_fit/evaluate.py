"""Four-fold structural evaluation. Compare the inferred bindings before rendering."""

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image

from tabby.check import blocks, cells, ids

from .encode import encode, export
from .learn import box, load, proper_parts
from .sources import CACHE, ROSTER, RUN, load_skill


def intersection(a, b):
    def area(r):
        return float(np.maximum(0, r[2:] - r[:2]).prod())

    overlap = area(np.r_[np.maximum(a[:2], b[:2]), np.minimum(a[2:], b[2:])])
    return overlap / max(0.0001, area(a) + area(b) - overlap)


def compare(predicted, guess, teacher, truth):
    def links(scene, root):
        return {
            k: (v["parent"] if k != root else "setting")
            for k, v in proper_parts(scene, root).items()
        }

    expected = links(teacher, truth)
    got = links(predicted, guess)
    matches = {}
    for key, parent in expected.items():
        if got.get(key) != parent:
            continue
        delta = np.subtract(
            predicted["groups"][key]["pivot"], teacher["groups"][key]["pivot"]
        )
        matches[key] = {
            "box_iou": intersection(box(predicted, key), box(teacher, key)),
            "pivot_error": float(np.linalg.norm(delta)),
        }
    n = len(matches)
    den = (len(expected) + len(got)) / 2
    return {
        "guessed": guess,
        "correct": int(guess == truth),
        "links_f1": n / den,
        "placed_f1": sum(v["box_iou"] >= 0.3 for v in matches.values()) / den,
        "soft_f1": sum(v["box_iou"] for v in matches.values()) / den,
        "subject_iou": matches.get(truth, {}).get("box_iou", 0.0),
        "expected": expected,
        "inferred": got,
        "matching": matches,
    }


def evaluate(job, enhanced=False):
    label, fold, k = job
    skill = load_skill()
    ref, bounds = skill.reference(CACHE / f"{k}.jpg")
    out = RUN / "v2" if enhanced else RUN
    model, weights = load(CACHE / (f"v2-fold-{fold}" if enhanced else f"fold-{fold}"))
    # This path never sees teacher data, filename, subject or a crop at prediction.
    scene, choices = encode(model, weights, ref, bounds)
    prior, _ = encode(model, weights, ref, bounds, prior=True)
    teacher = skill.read(RUN / "teachers" / str(k) / "scene.json")
    guess = choices["subject"]
    forced = (
        scene
        if label == guess
        else encode(model, weights, ref, bounds, forced=label)[0]
    )
    given_prior = (
        prior
        if label == guess
        else encode(model, weights, ref, bounds, forced=label, prior=True)[0]
    )
    result = {"uid": k, "fold": fold, "truth": label}
    for key, s, n in [
        ("prior", prior, guess),
        ("image", scene, guess),
        ("supplied_label", forced, label),
        ("supplied_prior", given_prior, label),
    ]:
        result[key] = compare(s, n, teacher, label)
    folder = out / "predictions" / str(k)
    export(folder, scene, choices, ref, skill)
    return result


def check_edit(out=RUN):
    skill = load_skill()
    folder = out / "predictions/40971"
    p = skill.read(folder / "scene.json")
    if "head" not in p["groups"]:
        return {"available": False}
    patch = {"groups/head/turn_deg": -14}
    moved = skill.edited(p, patch)
    original = skill.render(p)
    after = skill.render(moved)
    change = (original != after).any(2)
    active = blocks(cells(ids(p, "head") | ids(moved, "head")))
    skill.save(folder / "edit.patch.json", patch)
    Image.fromarray(after).save(folder / "edited.png")
    assert change.any() and not change[~active].any()
    return {
        "available": True,
        "changed": int(change.sum()),
        "outside_head_blocks": int(change[~active].sum()),
        "changed_in_child_blocks": {
            k: int(change[blocks(cells(ids(p, k) | ids(moved, k)))].sum())
            for k in ["eye", "bill"]
        },
    }


def aggregate(rows):
    result = {}
    for method in ("image", "prior", "supplied_label", "supplied_prior"):
        result[method] = {
            key: float(np.mean([r[method][key] for r in rows]))
            for key in ("correct", "subject_iou", "links_f1", "placed_f1", "soft_f1")
        }
    rng = np.random.default_rng(4657)

    # Paired resampling of whole images within each subject.
    def interval(values):
        x = np.asarray(values).reshape(6, 4)
        means = np.take_along_axis(
            x[None, :, :], rng.integers(0, 4, (5000, 6, 4)), axis=2
        ).mean((1, 2))
        return [float(n) for n in np.percentile(means, [2.5, 97.5])]

    result["intervals"] = {
        "accuracy": interval([r["image"]["correct"] for r in rows]),
        "soft_f1_gain": interval(
            [r["image"]["soft_f1"] - r["prior"]["soft_f1"] for r in rows]
        ),
    }
    return result


if __name__ == "__main__":
    jobs = [(name, i, k) for name, row in ROSTER.items() for i, k in enumerate(row)]
    with ProcessPoolExecutor(3) as pool:
        rows = list(pool.map(evaluate, jobs))
    report = aggregate(rows)
    report["edit"] = check_edit()
    print(json.dumps(report, indent=2))
    (RUN / "evaluation.json").write_text(
        json.dumps({**report, "cases": rows}, indent=2) + "\n"
    )
