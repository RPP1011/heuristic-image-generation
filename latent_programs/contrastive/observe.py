"""Re-index RGB evidence under the spoken words, including possible distractions."""

import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import cv2
import numpy as np
import orjson

from contours.stage import CACHE as SPEECH
from contours.support import preview
from discovery.review import SET
from knowledge.fetch import digest
from quality.data import CACHE as PHOTOS
from recurrence.features import contrast, features
from referents.memory import index, rule, summarize
from referents.speech import FUNCTION, cues

from .data import CACHE, ROOT

Q = 16384


def tokens(rows):
    return {
        word
        for text, _ in rows
        for phrase, *_ in text
        for word in re.findall("[a-z]{2,}", phrase)
    }


def vocabulary(data):
    counts = Counter(w for rows in data.values() for w in tokens(rows))
    other = {
        w
        for w, n in counts.items()
        if len(w) >= 3 and w not in FUNCTION and 24 <= n <= 1450
    }
    return other | set(SET["words"])


def one(item, *, words, teacher):
    cv2.setNumThreads(1)
    uid, rows = item
    allowed = {teacher[uid]} if teacher else words
    names = sorted(tokens(rows) & (words | allowed))
    events = list(cues(rows, allowed))
    result = []
    if events:
        rgb = preview(cv2.imread(str(PHOTOS / (uid + ".jpg")))[:, :, ::-1].copy())
        x = features(rgb)
        idx = index(rgb)
        for ev, cue in events:
            score = float(cue[0] @ rule())
            # Keep the shape of each event separate. A conditional pool is a sum
            # over these same observations, with no new fitted coefficients.
            a = summarize(idx, ev, score)
            b = contrast(x, ev, rgb.shape[:2]) * a[1]
            q = np.rint(Q * np.r_[a, b])
            assert np.isfinite(q).all() and abs(q).max() <= np.iinfo(np.int32).max
            result.append((ev[0], q.astype("i4")))
    return uid, names, result


def run():
    CACHE.mkdir(exist_ok=True, parents=True)
    ROOT.mkdir(exist_ok=True, parents=True)
    teacher = {k: w for w, ids in SET["lessons"].items() for k in ids}
    corpus = {}
    for split in ("fit", "lessons"):
        data = orjson.loads((SPEECH / (split + ".json")).read_bytes())
        if split == "fit":
            assert set(data) == set(SET["train"])
            words = vocabulary(data)
            assert not words.intersection(SET["lessons"])
            print(len(words), "reference terms", flush=True)
        else:
            assert set(data) == set(teacher) and not set(data).intersection(
                SET["train"]
            )
        process = partial(
            one, words=words, teacher=teacher if split == "lessons" else {}
        )
        records = {}
        values = []
        with ProcessPoolExecutor(max_workers=3) as pool:
            for i, (uid, mentioned, batch) in enumerate(
                pool.map(process, sorted(data.items()), chunksize=12), 1
            ):
                records[uid] = [mentioned, [w for w, _ in batch]]
                values.extend(x for _, x in batch)
                if i % 500 == 0:
                    print(split, i, len(values), flush=True)
        bank = np.stack(values)
        assert bank.dtype == np.int32
        # Preserve the wider signed range for log size and gradients.
        path = CACHE / (split + ".npz")
        np.savez_compressed(path, events=bank.astype("i4"))
        corpus[split] = {"records": records, "count": len(bank), "hash": digest(path)}
        print(split, len(bank), digest(path), flush=True)
        del bank, values, data
    (ROOT / "index.json").write_bytes(
        orjson.dumps(dict(words=sorted(words), q=Q, **corpus)) + b"\n"
    )


if __name__ == "__main__":
    run()
