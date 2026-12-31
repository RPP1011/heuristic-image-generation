"""The photo split is applied before decoding. Stream only IDs and image bytes."""
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

OUT = Path("run/partfirst/photos")
LIBRARY = json.loads(Path("run/partstudy/library.json").read_bytes())
WORDS = LIBRARY["words"]
SIZE = 160
BACKGROUND = [241, 237, 222]


def held(uid):
    return int.from_bytes(hashlib.sha256(f"149/{uid}".encode()).digest(), "big") % 5 == 0


def roster(test):
    result = defaultdict(list)
    for word in WORDS:
        for uid in LIBRARY["programs"][word]["ids"]:
            if held(uid) == test:
                result[uid].append(word)
    assert len(result) == (524 if test else 2000)
    assert sum(map(len, result.values())) == (634 if test else 2418)
    return result


def photos(test):
    requested = roster(test)
    meta = json.loads(Path("cache/quality/photos.json").read_bytes())
    seen = set()
    for shard in range(6):
        path = Path("cache/knowledge", f"shard{shard:02d}.parquet")
        for batch in pq.ParquetFile(path).iter_batches(32, columns=["image_id","image.bytes"], use_threads=False):
            ids = list(map(str,batch.column(0).to_pylist()))
            for i, uid in enumerate(ids):
                if uid not in requested:
                    continue
                assert uid not in seen
                seen.add(uid)
                buf = batch.column(1).field("bytes")[i].as_py()
                part, w, h, sha = meta[uid]
                assert part == shard and hashlib.sha256(buf).hexdigest() == sha
                image = cv2.imdecode(np.frombuffer(buf,np.uint8),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
                assert image.shape[:2] == (h,w)
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                for word in requested[uid]:
                    weak = np.load(Path("cache/recurrence/support",f"{uid}-{word}.npy"))
                    yield uid, word, image, weak
        print("shard",shard,len(seen),flush=True)
    assert seen == set(requested)


def largest(mask):
    n, ids, boxes, _ = cv2.connectedComponentsWithStats(mask.astype("uint8"))
    return (ids == 1 + np.argmax(boxes[1:,4])).astype("uint8") if n>1 else mask


def localize(image, weak):
    # The trace has a 128-pixel long side. Sample in the original RGB frame.
    h,w = weak.shape
    mask = largest(weak>=0.5)
    x,y,bw,bh = cv2.boundingRect(mask)
    assert bw*bh>0
    scale = SIZE / (1.24*max(bw,bh))
    def project(a, edge):
        sy,sx = a.shape[:2]
        dx,dy = scale*w/sx,scale*h/sy
        m = np.float32([[dx,0,(SIZE-1+dx)/2-scale*(x+bw/2)],
                        [0,dy,(SIZE-1+dy)/2-scale*(y+bh/2)]])
        return cv2.warpAffine(a,m,(SIZE,SIZE),borderMode=edge)
    rgb = project(image,cv2.BORDER_REPLICATE)
    support = project(mask.astype("f"),cv2.BORDER_CONSTANT)>=0.5
    use = support.astype("uint8")
    inner = cv2.distanceTransform(use,cv2.DIST_L2,3)
    outer = cv2.distanceTransform(1-use,cv2.DIST_L2,3)
    labels = np.where(support,cv2.GC_PR_FGD,cv2.GC_PR_BGD).astype("uint8")
    labels[outer>12] = cv2.GC_BGD
    labels[inner>=0.62*inner.max()] = cv2.GC_FGD
    cv2.setRNGSeed(17)
    cv2.grabCut(rgb,labels,None,None,None,1,cv2.GC_INIT_WITH_MASK)
    refined = largest(labels&1)
    if (refined & use).sum()/(refined | use).sum() >= 0.46:
        use = refined
    return rgb,use
