"""Fetch exact non-image training data. Never import or execute downloaded Python."""
from urllib.request import urlretrieve
from pathlib import Path
import hashlib
assets=[
 ('anno.zip','https://s3.us-east-1.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip',
  '113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268'),
 ('wordnet.zip','https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/wordnet.zip',
  'cbda5ea6eef7f36a97a43d4a75f85e07fccbb4f23657d27b4ccbc93e2646ab59'),
 ('lvis.py','https://raw.githubusercontent.com/facebookresearch/detectron2/main/detectron2/data/datasets/lvis_v1_categories.py',
  '2fd8d25a76e465710bb87af0f9d7591ff3292e2eeb14bf921a6277c4fe67fc6a')]
if __name__=='__main__':
    for name,url,expected in assets:
        f=Path(name)
        if not f.exists():urlretrieve(url,f)
        if hashlib.sha256(f.read_bytes()).hexdigest()!=expected:raise ValueError('Unexpected data for '+name)
        print(name,'OK')
