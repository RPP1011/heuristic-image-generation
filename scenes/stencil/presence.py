"""Normalize the two non-broad detection manifests into the same format as fresh_presence.json."""
from plan import read,save
if __name__=='__main__':
    for group in ('focus','natural'):
        boxes=read(group+'_boxes')
        save(group+'_presence',{k:{c:s for c,(s,_) in v.items()} for k,v in boxes.items()})
