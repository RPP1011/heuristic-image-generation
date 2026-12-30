"""Weakly supervised phrase grounding. No caption or image retrieval at inference."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import zipfile

from language import parse, COLORS, NUMBERS, vocabulary, DIRECTION

MODEL = Path('phrases.json')


def tokens(caption):
    return re.findall(r"[a-z]+|[0-9]+", caption.lower())


def phrases(words):
    for i in range(len(words)):
        for j in range(i + 1, min(i + 3, len(words)) + 1):
            yield i, j, ' '.join(words[i:j])


def dataset(split):
    with zipfile.ZipFile('anno.zip') as f:
        a = json.load(f.open(f'annotations/instances_{split}2017.json'))
        classes = {c['id']: c['name'] for c in a['categories']}
        labels = defaultdict(set)
        for entry in a['annotations']:
            if not entry['iscrowd']:
                labels[entry['image_id']].add(classes[entry['category_id']])
        del a
        caps = json.load(f.open(f'annotations/captions_{split}2017.json'))['annotations']
    return classes, labels, caps


def train():
    classes, labels, captions = dataset('train')
    # Count independent images instead of counting the five descriptions as votes.
    by_image = defaultdict(list)
    for item in captions:
        by_image[item['image_id']].append(item['caption'])
    del captions
    totals = Counter()
    base = Counter()
    co = defaultdict(Counter)
    for i, texts in by_image.items():
        terms = {p for s in texts for _, _, p in phrases(tokens(s))}
        base.update(labels[i])
        totals.update(terms)
        for p in terms:
            if totals[p] > 10:
                co[p].update(labels[i])
    lex = {}
    for p, count in sorted(totals.items()):
        if count < 65:
            continue
        best = (0., '', 0.)
        for label, positive in co[p].items():
            prior = base[label]/len(by_image)
            posterior = (positive+10*prior)/count
            score = (posterior-prior)/(1-prior)
            best = max(best, (score, label, posterior))
        score, label, posterior = best
        if score < .52:
            continue
        lex[p] = [label, round(score, 4), count]
    # Discard redundant phrases where a shorter subphrase already carries the signal.
    result = {}
    for p in sorted(lex, key=lambda p:(len(p), p)):
        name, score, count = lex[p]
        if any(t in result and result[t][0] == name and result[t][1] >= score-.04
               for _, _, t in phrases(p.split()) if t != p):
            continue
        result[p] = lex[p]
    model = dict(names=sorted(classes.values()), examples=len(by_image), phrases=result)
    print('learned', len(result), 'phrases from', len(by_image), 'images', flush=True)
    MODEL.write_text(json.dumps(model, sort_keys=True, indent=1)+'\n')
    return model


class Grounder:
    def __init__(self, model=None):
        model = model or json.loads(MODEL.read_text())
        self.names, self.lex = model['names'], model['phrases']
        self.literal = vocabulary(self.names)

    def project(self, caption, learned=True):
        words = tokens(caption)
        candidates = []
        for i, j, term in phrases(words):
            if term in self.literal:
                # "Orange" can be either an object or material color.
                if term == 'orange' and j < len(words) and words[j] in self.literal:
                    continue
                candidates.append((-1., i-j, i, j, self.literal[term]))
            elif learned and term in self.lex:
                label, score, _ = self.lex[term]
                candidates.append((-score, i-j, i, j, label))
        claimed, seen, spans = set(), set(), []
        for neg, _, i, j, label in sorted(candidates):
            if label in seen or claimed.intersection(range(i, j)):
                continue
            claimed.update(range(i, j))
            seen.add(label)
            spans.append((i, j, label, -neg))
            if len(spans) == 4:
                break
        slots, evidence = [], []
        stop = 0
        for i, j, label, score in sorted(spans):
            modifiers = words[max(stop,i-3):i]
            color = next((w for w in reversed(modifiers) if w in COLORS), None)
            count = next((NUMBERS[w] for w in reversed(modifiers) if w in NUMBERS), 1)
            slots.extend([dict(name=label, color=color) for _ in range(min(count, 4-len(slots)))])
            evidence.append(dict(term=' '.join(words[i:j]), label=label, weight=score))
            stop = j
            if len(slots) == 4:
                break
        if not slots:
            raise ValueError('No supported object identified')
        relation = None
        if len(slots) == len(spans) == 2:
            a, b = sorted(spans)
            between = ' ' + ' '.join(words[a[1]:b[0]]) + ' '
            relation = next((v for k, v in DIRECTION.items() if ' '+k+' ' in between), None)
        return dict(objects=slots, direction=relation, background=None), evidence

    def compile(self, caption):
        try:
            return parse(caption, self.names), []
        except ValueError:
            return self.project(caption)


def evaluate(model):
    ground = Grounder(model)
    _, labels, data = dataset('val')
    stats = {}
    for mode in (False, True):
        hits = proposed = total = accepted = any_match = 0
        for item in data:
            actual = labels[item['image_id']]
            try:
                program, _ = ground.project(item['caption'], learned=mode)
                guess = {s['name'] for s in program['objects']}
            except ValueError:
                guess = set()
            accepted += int(bool(guess))
            any_match += int(bool(actual & guess))
            hits += len(actual & guess)
            proposed += len(guess)
            total += len(actual)
        stats['learned' if mode else 'literal'] = dict(
            captions=len(data), accepted=accepted, any_match=any_match, correct_labels=hits,
            proposed=proposed, all_annotated=total, precision=hits/proposed, recall=hits/total)
    print(stats)
    Path('captions.json').write_text(json.dumps(stats, indent=2)+'\n')


if __name__ == '__main__':
    evaluate(train())
