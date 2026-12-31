"""Merge measurements made with identical judges in two disjoint processes."""
from plan import read,save
def main():
    for name in [g+'_'+f for g in ('fresh','focus','natural') for f in ('hashes','scores')]+['binding','neighbors','fresh_boxes','fresh_presence']:
        a,b=read('cpu/'+name),read('sprint/'+name)
        if isinstance(a,list):
            assert not {v['method'] for v in a}&{v['method'] for v in b}
            merged=a+b
        else:
            assert not a.keys()&b.keys()
            merged={**a,**b}
        save(name,merged)
    print('MERGED')
if __name__=='__main__':main()
