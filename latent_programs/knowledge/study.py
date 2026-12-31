"""Score the fixed program once on independent source units. No test-time rule selection."""

import json
import os
import sqlite3
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from .fetch import ROOT, digest
from .model import NAMES, Knowledge, losses
from .observations import DB, FIELDS, reserved, rows

OUT = Path(os.environ.get("KNOWLEDGE_RUN", "run/knowledge"))
SEED = 7854


def nouns():
    path = ROOT / "wordnet.zip"
    if (
        digest(path)
        != "cbda5ea6eef7f36a97a43d4a75f85e07fccbb4f23657d27b4ccbc93e2646ab59"
    ):
        raise ValueError("unexpected WordNet version")
    with ZipFile(path) as z:
        return {
            line.split()[0].decode()
            for line in z.read("wordnet/index.noun").splitlines()
            if line and not line.startswith(b" ")
        }


def mean_by_type(values, word_id):
    return (np.bincount(word_id, weights=values) / np.bincount(word_id)).mean()


def interval(gain, unit, word_id):
    # Freeze per-word weights. Sample whole source IDs to retain within-source correlations.
    ids = np.unique(unit, return_inverse=True)[1]
    weight = 1 / np.bincount(word_id)[word_id]
    mass = np.bincount(ids, weights=weight)
    weighted = np.bincount(ids, weights=weight * gain)
    rng = np.random.default_rng(SEED)
    draws = []
    for _ in range(20):
        idx = rng.integers(len(mass), size=(100, len(mass)))
        draws.extend(weighted[idx].sum(1) / mass[idx].sum(1))
    return [
        float(weighted.sum() / mass.sum()),
        *np.quantile(draws, [0.025, 0.975]).tolist(),
    ]


def summary(metrics, words, sources, mask):
    if not mask.any():
        return {"events": 0}
    types, idx = np.unique(words[mask], return_inverse=True)
    means = {k: float(mean_by_type(x[mask], idx)) for k, x in metrics.items()}
    return {
        "events": int(mask.sum()),
        "words": len(types),
        "units": len(set(sources[mask])),
        "bits": means,
    }


def field_scores(model, old, field, events, lexicon, counts, pairs, simple, ledger):
    i = list(FIELDS).index(field)
    cases = [e for e in events if e.values[i] >= 0]
    if not cases:
        return None
    y = np.array([e.values[i] for e in cases])
    words = np.array([e.word for e in cases])
    units = np.array([e.source for e in cases])
    mask = np.array([e.word in lexicon for e in cases])
    support = np.array([counts[e.word] for e in cases])
    novel = np.array([reserved(e.word) for e in cases])
    newpair = np.array(
        [bool(e.previous) and (e.word, e.previous) not in pairs for e in cases]
    )
    rng = np.random.default_rng(SEED)
    permutation = rng.permutation(len(cases))
    shifted = [replace(e, word=cases[j].word) for e, j in zip(cases, permutation)]
    scrambled = [
        replace(e, history=cases[j].history) for e, j in zip(cases, permutation)
    ]
    erased = [replace(e, word="<unknown>") for e in cases]
    result = []

    def predict(m, x):
        return m.batch(field, x)

    for j in range(0, len(y), 1024):
        a = slice(j, j + 1024)
        votes = model.hypotheses(field, cases[a])
        q = np.einsum("nbc,b->nc", votes, np.array(model.program[field]) / 255)
        options = dict(zip(NAMES, votes.transpose(1, 0, 2)))
        options.update(
            program=q,
            before=predict(old, cases[a]),
            no_word=predict(model, erased[a]),
            shuffled_word=predict(model, shifted[a]),
            shuffled_history=predict(model, scrambled[a]),
        )
        report = {k: losses(p, y[a]) for k, p in options.items()}
        report["confidence"] = q.max(1)
        report["correct"] = q.argmax(1) == y[a]
        foil = np.array([e.foil[i] for e in cases[a]])
        for name in ("program", "word", "history", "no_word"):
            p = options[name]
            advantage = p[np.arange(len(p)), y[a]] - p[np.arange(len(p)), foil]
            report["foil_" + name] = np.where(
                foil < 0, np.nan, 0.5 + 0.5 * np.sign(advantage)
            )
        result.append(report)
    parts = {k: np.concatenate([r[k] for r in result]) for k in result[0]}
    conf, hit = parts.pop("confidence"), parts.pop("correct")
    foils = {k: parts.pop(k) for k in list(parts) if k.startswith("foil_")}
    stats = {"all": summary(parts, words, units, np.ones(len(y), bool))}
    if not mask.any():
        return stats
    for name, take in {
        "nouns": mask,
        "reserved": novel & mask,
        "established": mask & ~novel,
        "unknown": mask & (support == 0),
        "rare": mask & (support >= 1) & (support < 5),
        "medium": mask & (support >= 5) & (support < 50),
        "common": mask & (support >= 50),
        "new_pair": mask & newpair,
    }.items():
        stats[name] = summary(parts, words, units, take)
    idx = np.unique(words[mask], return_inverse=True)[1]
    stats["simple"] = simple
    stats["paired_bits_saved"] = {
        k: interval((parts[k] - parts["program"])[mask], units[mask], idx)
        for k in (simple, "before", "no_word", "shuffled_word", "shuffled_history")
    }
    stats["paired_bits_saved"]["best_single_on_test"] = min(
        (
            interval((parts[k] - parts["program"])[mask], units[mask], idx)
            for k in NAMES
        ),
        key=lambda a: a[0],
    )
    bins = np.floor(conf[mask] * 10).clip(0, 9).astype(int)
    stats["noun_calibration"] = {
        "correct": float(hit[mask].mean()),
        "confidence": float(conf[mask].mean()),
        "ece": float(
            np.abs(np.bincount(bins, weights=conf[mask] - hit[mask])).sum() / len(bins)
        ),
    }
    stats["same_narration"] = {
        k: float(np.nanmean(v[mask]))
        for k, v in foils.items()
        if np.isfinite(v[mask]).any()
    }
    gain = parts["no_word"] - parts["program"]
    ordered = np.flatnonzero(mask)[np.argsort(gain[mask])]
    stats["examples"] = []
    for j in (ordered[0], ordered[len(ordered) // 2], ordered[-1]):
        e = cases[j]
        stats["examples"].append(
            {
                "word": e.word,
                "source": e.source,
                "record": e.record,
                "target": e.values[i],
                "gain": float(gain[j]),
                "prediction": int(
                    model.predict(field, e.word, e.previous, e.history).argmax()
                ),
            }
        )
    # One line per term. A reader can audit tail performance without raw photos.
    types, inverse = np.unique(words[mask], return_inverse=True)
    totals = np.bincount(inverse)
    means = {
        k: np.bincount(inverse, weights=v[mask]) / totals for k, v in parts.items()
    }
    for j, word in enumerate(types):
        print(
            json.dumps(
                {
                    "corpus": cases[0].source.split("/")[0],
                    "field": field,
                    "word": word,
                    "support": counts[word],
                    "events": int(totals[j]),
                    "held_type": reserved(word),
                    "bits": {k: round(float(v[j]), 6) for k, v in means.items()},
                }
            ),
            file=ledger,
        )
    return stats


def evaluate(db, model, old, counts, pairs, simple):
    out = {}
    lex = nouns()
    with (OUT / "terms.jsonl").open("w") as ledger:
        for dataset in ("coco", "ovis", "open"):
            events = [
                e
                for e in rows(db, "external" if dataset == "open" else "test")
                if e.source.startswith(dataset + "/")
            ]
            if not events or not model.sources.isdisjoint(e.source for e in events):
                raise ValueError("missing or leaked test fold")
            out[dataset] = {}
            for field in FIELDS:
                stats = field_scores(
                    model, old, field, events, lex, counts, pairs, simple[field], ledger
                )
                if stats:
                    out[dataset][field] = stats
                    print(
                        dataset,
                        field,
                        stats.get("nouns", {}).get("words"),
                        stats.get("paired_bits_saved"),
                        flush=True,
                    )
    return out


def main():
    started = time.perf_counter()
    db = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    manifest = json.loads(db.execute("SELECT data FROM manifest").fetchone()[0])
    fit = json.loads((OUT / "program.json").read_text())
    if digest(ROOT / "statistics.json") != fit["statistics_sha256"]:
        raise ValueError("recompute calibration on these sources and refit")
    if (ROOT / "statistics.manifest").read_text() != digest(DB):
        raise ValueError("indexed evidence changed after calibration")
    if (OUT / "manifest.json").exists() and json.loads(
        (OUT / "manifest.json").read_text()
    ) != manifest:
        raise ValueError("input mismatch, use a new KNOWLEDGE_RUN directory")
    program = {k: v["weights"] for k, v in fit["rules"].items()}
    simple = {k: NAMES[np.argmin(v["single"][:4])] for k, v in fit["rules"].items()}
    model = Knowledge(program)
    initial = list(rows(db, "fit"))
    model.observe(initial)
    model.save(ROOT / "initial.npz")
    old = Knowledge.load(ROOT / "initial.npz")
    later = list(rows(db, "revision"))
    revision = model.revise(later)
    model.save(OUT / "memory.npz")
    model = Knowledge.load(OUT / "memory.npz")
    counts = Counter(e.word for e in initial + later)
    pairs = {(e.word, e.previous) for e in initial + later}
    lex = nouns()
    info = {
        "counts": manifest["events"],
        "sources": manifest["units"],
        "photos": manifest["photos"],
        "training_terms": len(counts),
        "noun_types": len(counts.keys() & lex),
        "reserved_nouns": sum(reserved(w) for w in counts.keys() & lex),
        "shared_groups": len(set(model.group) - {0}),
        "specializations": {k: len(v) for k, v in model.splits.items()},
        "memory_bytes": (OUT / "memory.npz").stat().st_size,
        "revision": revision,
        "prepare_seconds": time.perf_counter() - started,
    }
    print({k: v for k, v in info.items() if k != "revision"}, flush=True)
    info["results"] = evaluate(db, model, old, counts, pairs, simple)
    info["total_seconds"] = time.perf_counter() - started
    for path, data in (("study.json", info), ("manifest.json", manifest)):
        (OUT / path).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
