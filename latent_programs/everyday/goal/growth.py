"""How much of DiffusionDB would N more nouns reach? Nouns are chosen on one half of the prompts and scored on the other."""
import prompts_cov as P, find_things as T; from collections import Counter
def run(P_,Ns=(0,50,100,200,500,1000,2000,4000)):
    A=[set(T.nouns(x)) for x in P_]; A=[a for a in A if a]; tr,te=A[::2],A[1::2]; K={w for a in A for w in a if P.ok(w)}; m=Counter(w for a in tr for w in a if w not in K); add=[w for w,_ in m.most_common(max(Ns))]
    for n in Ns:
        X=K|set(add[:n]); print(f"+{n:5}: whole prompt {sum(a<=X for a in te)/len(te):.1%}, mentions {sum(len(a&X) for a in te)/sum(map(len,te)):.1%}")
    return add
if __name__=='__main__':
    import json; add=run(P.D['DiffusionDB']); json.dump(add[:1000],open(P.where.GOAL+'/backlog_diffusiondb.json','w')); print(add[:150])
    print('COCO'); print(run(P.D['COCO val2017'],(0,20,50,100,200,500,1000))[:60]); print('Parti'); run(P.D['PartiPrompts'],(0,100,300))
