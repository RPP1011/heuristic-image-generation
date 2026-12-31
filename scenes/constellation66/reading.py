"""Optional language correction. Keep these post-hoc results outside the original benchmark."""
from constellation import Constellation
import re

def normalize_subjects(text):
    # A modal after a subject pronoun and before a verb does not denote a container.
    text=re.sub(r'\b(I|we|you|they|he|she|it)\s+can\s+(?=[a-z])',r'\1 ',text,flags=re.I)
    # These two plural forms are a single category-level drawing in the bank.
    return re.sub(r'\b(?:a|one)\s+pair\s+of\s+(scissors|skis)\b',r'one \1',text,flags=re.I)

class Reading(Constellation):
    def __init__(self):super().__init__('guard')
    def plan(self,text,seed):
        normalized=normalize_subjects(text)
        p=super().plan(normalized,seed)
        p['reading']=dict(original=text,normalized=normalized)
        return p

if __name__=='__main__':
    import argparse
    from pathlib import Path
    from draw import embed,export
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('text')
    ap.add_argument('--seed',type=int,default=27)
    ap.add_argument('--out',type=Path,default=Path('read.png'))
    a=ap.parse_args()
    e=Reading();p=e.plan(a.text,a.seed)
    print(p['reading'],[l['kind'] for l in p['layers']])
    export(a.out,embed(e,p))
