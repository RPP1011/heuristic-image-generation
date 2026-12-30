"""Phrase retrieval, foreground grouping, and layout inferred from training analogues."""
from collections import Counter
import re
from pathlib import Path
import json

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
import common
from captions import Grounder



def clean(s):
    words = re.findall('[a-z0-9]+', s.lower())
    return ' '.join(w[:-1] if len(w)>3 and w.endswith('s') and not w.endswith(('ss','us')) else w for w in words)


class Planner:
    def __init__(self):
        self.records = json.loads(Path('training.json').read_text())
        self.ground = Grounder()

        self.vec = TfidfVectorizer(ngram_range=(1,2), sublinear_tf=True, min_df=3,
                                   stop_words='english', dtype=np.float32)
        self.captions = self.vec.fit_transform([' '.join(clean(c) for c in r['captions'])
                                                for r in self.records])
        n = len(self.records)
        self.counts = {k:np.zeros(n,'f') for k in self.ground.names}
        self.size = {k:np.zeros(n,'f') for k in self.ground.names}
        self.cost = {k:np.ones(n,'f') for k in self.ground.names}
        self.clutter = np.zeros(n, 'f')
        for i, r in enumerate(self.records):
            self.clutter[i] = sum(o['area'] for o in r['objects'])
            for o in r['objects']:
                size = o['area']
                a = o['name']
                if self.counts[a][i] == 0:
                    self.size[a][i] = size
                    x,y,w,h = o['box']
                    cropped = min(x-w/2, y-h/2, 1-x-w/2, 1-y-h/2) < .014
                    # Enclosed or overlapping instances often hide a limb or wheel.
                    overlap = 0
                    for second in r['objects']:
                        if second == o:
                            continue
                        u,v,b,c = second['box']
                        iw = min(x+w/2,u+b/2)-max(x-w/2,u-b/2)
                        ih = min(y+h/2,v+c/2)-max(y-h/2,v-c/2)
                        overlap += max(0.,iw)*max(0.,ih)/(w*h)
                    self.cost[a][i] = min(1., .85*cropped + .08*(len(o['polys'])-1) + .56*overlap)
                self.counts[a][i] += 1

    def interpret(self, prompt):
        program, evidence = self.ground.compile(prompt)
        if evidence:
            # Explicit objects outrank weak contextual guesses such as
            # inferring a person from an activity verb.
            explicit = {s['label'] for s in evidence if s['weight']==1}
            keep = {s['label'] for s in evidence if s['weight'] >= (.86 if explicit else .58)}
            if keep:
                program['objects'] = [o for o in program['objects'] if o['name'] in keep]
            if len(program['objects']) != 2:
                program['direction'] = None
        if not program['objects']:
            raise ValueError('Unrecognized subject')
        return program, evidence

    def plan(self, prompt, seed):
        rng = np.random.default_rng(seed)
        prog, terms = self.interpret(prompt)
        text = self.vec.transform([clean(prompt)])
        relevance = (self.captions @ text.T).toarray().ravel()
        want = Counter(o['name'] for o in prog['objects'])
        keys = sorted(want)
        hit = sum(np.minimum(1., self.counts[k]/want[k]) for k in keys)/len(keys)
        area = np.maximum.reduce([self.size[k] for k in keys])
        cuts = sum(self.cost[k] for k in keys)/len(keys)
        # Prefer relevant scene analogues where the foreground can be removed.
        scene = relevance + .23*hit - .28*self.clutter - .5*area - .035*cuts
        choose = np.flatnonzero((area < .30) & (hit > 0))
        if len(choose) < 4:
            raise ValueError('Insufficient contexts')
        best = choose[np.argsort(-scene[choose], kind='stable')[:18]]
        def draw(ids, scores, temperature, count):
            p = np.exp(np.clip((scores[ids] - scores[ids].max())/temperature, -35, 0))
            return rng.choice(ids, count, replace=False, p=p/p.sum()).tolist()
        backgrounds = draw(best, scene, .047, 3)
        # Estimate scale and ground contact from the nearest scenes.
        stats = {}
        for k in keys:
            good = [int(i) for i in best if self.size[k][i]>0]
            boxes = [next(o['box'] for o in self.records[i]['objects'] if o['name']==k) for i in good]
            stats[k] = np.median(boxes, axis=0).tolist() if boxes else [.5,.55,.42,.42]

        def subjects(needs):
            match = np.ones(len(hit), bool)
            penalty = np.zeros(len(hit))
            for k,n in needs.items():
                match &= self.counts[k] >= n
                penalty += np.minimum(np.abs(self.counts[k]-n),2)*.07
            usable = match & (area >= .03) & (area <= .68)
            usable[backgrounds] = False
            cost = relevance - penalty + .13*np.minimum(area/.20,1.) - .14*cuts
            return usable, cost

        # Only bind foreground instances together when the images support
        # a shared pose and no explicit left/right relation overrides it.
        program = []
        joint, value = subjects(want)
        if not prog['direction'] and sum(want.values()) > 1 and joint.sum() >= 5:
            ids = np.flatnonzero(joint)
            ids = ids[np.argsort(-value[ids])[:8]]
            i = draw(ids, value, .038, 1)[0]
            available = want.copy()
            members = []
            for n, o in enumerate(self.records[i]['objects']):
                if available[o['name']] > 0 and o['area'] > .014 and not o['cut']:
                    members.append(n)
                    available[o['name']] -= 1
            if not sum(available.values()):
                program.append(dict(source=i, members=members))
        if not program:
            for obj in prog['objects']:
                k = obj['name']
                used = backgrounds+[a['source'] for a in program]
                candidates = (self.size[k] >= .023) & (self.size[k] <= .74)
                candidates[used] = False
                if not candidates.any():
                    candidates = self.size[k]>0
                    candidates[used] = False
                ids = np.flatnonzero(candidates)
                if not len(ids):
                    raise ValueError('No usable donor')
                cost = (relevance - .80*self.cost[k] + .19*np.minimum(self.size[k]/.17,1) -
                        .035*np.minimum(3, self.counts[k]-1))
                ids = ids[np.argsort(-cost[ids])[:12]]
                i = draw(ids, cost, .05, 1)[0]
                n = next(n for n, o in enumerate(self.records[i]['objects']) if o['name']==k)
                program.append(dict(source=i, members=[n]))
        learned = None
        # When a joint pose is unavailable, estimate the relative placement of
        # two separate layers using paired training boxes.
        if len(program) == 2 and len(keys) == 2 and not prog['direction'] and joint.sum() >= 5:
            a, b = (o['name'] for o in prog['objects'])
            pairs = np.flatnonzero(joint)
            poses = []
            for idx in pairs[np.argsort(-relevance[pairs])[:24]]:
                boxes = [next(o['box'] for o in self.records[idx]['objects'] if o['name']==k)
                         for k in (a,b)]
                poses.append(boxes)
            poses = np.array(poses)
            bottom = poses[:,:,1] + poses[:,:,3]/2
            extent = np.max(poses[:,:,2:],axis=2)
            surface = int(np.argmax(np.median(extent,axis=0)))
            top = 1-surface
            if (np.mean(bottom[:,surface] > bottom[:,top]) >= .63 and
                np.median(extent[:,top]/extent[:,surface]) < .85):
                # Relative height of the contact point within the support box.
                contact = (bottom[:,top]-bottom[:,surface])/poses[:,surface,3]+1
                offset = (poses[:,top,0]-poses[:,surface,0])/poses[:,surface,2]
                learned = dict(support=surface, pairs=len(poses),
                               size=float(np.clip(np.median(extent[:,top]/extent[:,surface]),.23,.77)),
                               relative_x=float(np.clip(np.median(offset),-.24,.24)),
                               relative_y=float(np.clip(np.median(contact),.22,.79)))
        return dict(prompt=prompt, seed=seed, scene=prog, evidence=terms, placement=learned,
                    backgrounds=backgrounds, boxes=stats, foreground=program)
