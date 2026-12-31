"""Build small anonymous construction counts, grouped by photograph."""

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

CACHE = Path("cache/knowledge")
OUT = Path("../docs/prompt-memory.json")
DATA = "annotations/captions_train2017.json"
EXPECTED = "4b62086319480e0739ef390d04084515defb9c213ff13605a036061e33314317"
WN = "cbda5ea6eef7f36a97a43d4a75f85e07fccbb4f23657d27b4ccbc93e2646ab59"
PREPS = ("in front of", "next to", "on top of", "across from", "underneath",
         "near", "beside", "behind", "above", "under", "against", "through",
         "along", "on", "over", "in", "inside", "across", "by", "around")
EDGE = re.compile(r"\b(" + "|".join(PREPS) + r")\b")
DET = {"a", "an", "the", "some", "this", "that", "his", "her", "its", "their", "two", "three"}
STOP = set("""
is are were was be has have had it he she i they them with for as to and or at of from
out into up down very not no in on off all during there while over here too together
what looks like around front back behind top bottom side end left right center middle
lot group bunch couple pair kind sort variety collection image photo picture view scene
outside body background foreground each other area close distance way number something thing
different many several next large little small long big full tall old new short single
white orange red black green blue yellow brown gray grey purple silver pink colored
parked standing sitting lying flying moving riding walking eating holding playing
""".split()) | DET | set(PREPS)
MODIFIERS = set("""
red orange yellow green blue purple pink white gray grey black brown silver golden gold
wooden metal brick glass stone concrete steel plastic sandy snowy grassy rocky
striped spotted painted colorful tiled cloudy clear blue dark bright narrow empty
crowded busy open small large tall old modern vintage rustic wet
""".split())
ACTIONS = set("""
sitting standing sleeping lying resting perched hanging flying floating grazing running
walking swimming leaning parked riding traveling moving driving sailing passing playing
arranged placed displayed growing looking jumping landing crossing climbing gathered
suspended stretching laying waiting lined
""".split())


def dictionary():
    src = CACHE / "wordnet.zip"
    assert hashlib.sha256(src.read_bytes()).hexdigest() == WN
    with ZipFile(src) as z:
        senses = {}
        for line in z.read("wordnet/index.noun").decode().splitlines():
            if not line or line.startswith(" "):
                continue
            row = line.split()
            senses[row[0].replace("_", " ")] = row[6 + int(row[3]):]
        exceptions = dict(row.split()[:2] for row in z.read("wordnet/noun.exc").decode().splitlines())
        parents, concrete = {}, set()
        for line in z.read("wordnet/data.noun").decode().splitlines():
            if not line or line.startswith(" "):
                continue
            row = line.split("|",1)[0].split()
            i = 5 + 2*int(row[3],16)
            parents[row[0]] = [row[j+1] for j in range(i, i+4*int(row[i-1]), 4) if row[j]=="@"]
            if int(row[1]) in {5,6,8,13,15,17,18,19,20,27} or row[0] == "00007846":  # WordNet person.n.01
                concrete.add(row[0])
    first = {w: ids[0] for w, ids in senses.items()}
    physical = {w for w, ids in senses.items() if concrete.intersection(ids)}
    return first, exceptions, parents, concrete, physical


NOUNS, EXCEPTIONS, PARENTS, CONCRETE, PHYSICAL = dictionary()


def transfer(data):
    """First-sense noun, then at most eight broader senses. No inferred labels."""
    anchors = {}
    for word, rows in sorted(data.items()):
        if word in {"someone", "person", "man", "woman", "vehicle", "player", "kid", "boy", "girl", "child"}:
            continue
        if len(rows) >= 3 and sum(r[2] for r in rows) >= 40 and word in NOUNS:
            anchors[NOUNS[word]] = word
    aliases = {}
    for word, sense in NOUNS.items():
        if word in data or sense not in CONCRETE or word in STOP or not re.fullmatch("[a-z]{3,20}",word):
            continue
        frontier = [sense]
        for _ in range(9):
            matches = [anchors[x] for x in frontier if x in anchors]
            if matches:
                aliases[word] = matches[0]
                break
            frontier = [p for x in frontier for p in PARENTS[x] if p in CONCRETE or p in anchors]
    return aliases


def noun(word):
    if word in STOP or len(word) < 3 or word.endswith("ly"):
        return None
    if word.endswith("ing") and NOUNS.get(word) not in CONCRETE:
        return None
    if word in EXCEPTIONS:
        return EXCEPTIONS[word]
    if word.endswith("s") and not word.endswith("ss"):
        for w in (word[:-1], word[:-2] if word.endswith("es") else "", word[:-3]+"y" if word.endswith("ies") else ""):
            if w in NOUNS and w not in STOP and len(w) >= 3:
                return w
    return word if word in NOUNS else None


def head(words):
    if not words:
        return None
    base = noun(words[-1])
    if base and len(words) > 1 and words[-2] not in STOP and words[-2] + " " + base in NOUNS:
        return words[-2] + " " + base
    return base


def constructions(caption):
    line = re.sub("[^a-z,.;!? ]", " ", caption.lower())
    for m in EDGE.finditer(line):
        before = line[:m.start()].rstrip().split()
        after = line[m.end():].lstrip().split()
        if not before or not after:
            continue
        action = before.pop() if before[-1] in ACTIONS else ""
        if before and before[-1] in {"is", "are", "was", "were"}:
            before.pop()
        subject = head(before)
        if not subject or after[0] not in {"a", "an", "the"}:
            continue
        # Bound the object phrase by a function word, punctuation or action.
        tail = []
        for w in after[1:5]:
            clean = w.rstrip(",.;!?")
            if not clean or clean in ACTIONS or (clean in STOP and clean not in MODIFIERS):
                break
            tail.append(clean)
            if w != clean:
                break
        obj = head(tail)
        if after[1:2] == ["parking"] and after[2:3] and after[2].rstrip(",.;!?") == "lot":
            tail = ["parking", "lot"]
            obj = "parking lot"
        if obj == "parking" or subject not in PHYSICAL or obj not in PHYSICAL:
            continue
        if not obj or obj == subject or len(tail) > 3:
            continue
        if len(tail) > len(obj.split()) and tail[0] not in MODIFIERS:
            continue
        if len(tail) - len(obj.split()) > 1:
            continue
        yield (subject, m[1], obj), (action, " ".join([after[0], *tail]))


def records(use):
    with ZipFile(CACHE / "annotations.zip") as z:
        buf = z.read(DATA)
    assert hashlib.sha256(buf).hexdigest() == EXPECTED
    rows = json.loads(buf)["annotations"]
    grouped = defaultdict(list)
    for row in rows:
        uid = row["image_id"]
        if use(uid % 10):
            grouped[uid].append(row["caption"])
    for uid, captions in grouped.items():
        edges = defaultdict(set)
        for caption in captions:
            for key, form in constructions(caption):
                edges[key].add(form)
        yield uid, captions, edges


def fit():
    pairs = Counter()
    forms = defaultdict(Counter)
    attributes = Counter()
    photos = sentences = 0
    for _, captions, edges in records(lambda slot: slot >= 2):
        photos += 1
        sentences += len(captions)
        pairs.update(edges.keys())
        for key, observed in edges.items():
            forms[key].update(sorted(observed))
        seen = set()
        for caption in captions:
            words = re.findall("[a-z]+", caption.lower())
            for adj, word in zip(words, words[1:]):
                if adj in MODIFIERS and (n := noun(word)) and n in PHYSICAL:
                    seen.add((n, adj))
        attributes.update(seen)
    subjects, targets = Counter(), Counter()
    for (s, p, t), n in pairs.items():
        subjects[s] += n
        targets[p, t] += n
    data = defaultdict(list)
    for (s, p, t), count in sorted(pairs.items()):
        if count < 3:
            continue
        action_votes, tail_votes = Counter(), Counter()
        for (action, tail), votes in sorted(forms[s, p, t].items()):
            action_votes[action] += votes
            tail_votes[tail] += votes
        action, a_count = action_votes.most_common(1)[0]
        tail, t_count = tail_votes.most_common(1)[0]
        if action == "laying":
            action = "lying"
        if a_count < 2:
            action = ""
        if t_count < 2:
            continue
        data[s].append([p, t, count, targets[p,t], action, tail])
    attrs = defaultdict(list)
    for (s, adj), count in sorted(attributes.items()):
        if count >= 5 and adj not in {"small", "large", "tall", "open", "old", "dark", "bright"}:
            attrs[s].append([adj, count])
    memory = dict(photos=photos, captions=sentences, events=pairs.total(),
                  aliases=transfer(data), subjects={s:subjects[s] for s in data}, relations=data,
                  attributes={s:sorted(v, key=lambda r:-r[1])[:6] for s,v in attrs.items()},
                  popular=[[p,t] for (p,t),_ in targets.most_common(3)])
    OUT.write_text(json.dumps(memory, separators=(",",":"), sort_keys=True)+"\n")
    print(photos, sentences, "images and captions,", len(data), "heads,",
          sum(map(len, data.values())), "triples,", len(attrs), "modified nouns,", OUT.stat().st_size, "bytes")


def queries(split):
    for uid, _, edges in records(lambda slot: slot == split):
        by_head = defaultdict(list)
        for s,p,t in edges:
            by_head[s].append([p,t])
        for s,pairs in by_head.items():
            print(json.dumps([uid, s, pairs]))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("task", choices=["fit", "dev", "test"])
    mode = cli.parse_args().task
    if mode == "fit":
        fit()
    else:
        queries(int(mode == "dev"))
