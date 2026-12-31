"""Rank caption groups, then predict coherent sets of co-occurring words and objects."""
import json,numpy as np
from functools import lru_cache
from fit import tokens

class Corpus:
    def __init__(self):
        with np.load('corpus.npz',allow_pickle=False) as z:
            self.ids=z['ids'];self.objects=z['objects']
            self.labels={int(i):s for i,s in json.loads(str(z['labels'])).items()}
            self.ptr=z['ptr'];self.post=z['post'];self.freq=z['freq']
            self.words=z['vocab'].tolist()
        self.index={v:i for i,v in enumerate(self.words)}
        self.n=len(self.ids)
        self.prior=(self.objects>0).mean(0)
        count=np.bincount(self.post)
        self.idf=np.log((self.n+1)/(1+count))
        self.cut=np.cumsum(np.r_[0,count])
        perm=np.argsort(self.post,kind='stable')
        self.rows=np.repeat(np.arange(self.n,dtype='i'),np.diff(self.ptr))[perm]
        self.weight=(.3+.7*np.sqrt(self.freq[perm].astype('f')/5))
        self.norm=np.sqrt(20/(8+np.diff(self.ptr)))
    def top(self,text):
        words=sorted(tokens(text)&self.index.keys())
        if not words:return [],np.array([],int),np.array([])
        score=np.zeros(self.n)
        for w in words:
            i=self.index[w]
            a,b=self.cut[i:i+2]
            score[self.rows[a:b]]+=self.weight[a:b]*min(self.idf[i],6.)**.8
        score*=self.norm
        pool=np.flatnonzero(score>0)
        ix=pool[np.argsort(-score[pool],kind='stable')[:48]]
        return words,ix,score[ix]
    def infer(self,text,shuffled=False):
        words,ix,s=self.top(text)
        if not len(ix):return dict(words=[],support=[],classes=[],cues=[])
        if shuffled:ix=(ix+47741)%self.n
        # Smooth the class evidence across neighbors, downweight weak matches.
        w=np.power(s/s[0],4)
        w/=w.sum()
        visible=self.objects[ix]
        incidence=w@(visible>0)
        scale=w@(visible/255.)
        # Choose a single actor/prop set supported by a real scene.
        value=incidence*(1-np.minimum(.6,self.prior))**.5+.6*scale
        priority=np.argsort(-value)
        a=np.sqrt(visible/255.)
        score=s/s[0]+.42*(a@value)/np.maximum(1,np.linalg.norm(a,axis=1))
        center=int(np.argmax(score))
        # The center gives related terms extra support, but never supplies pixels.
        weights=w.copy()
        weights[center]+=.15
        evidence=np.zeros(len(self.words))
        for i,x in zip(ix,weights):
            l,h=self.ptr[i:i+2]
            evidence[self.post[l:h]]+=x*np.sqrt(self.freq[l:h]/5.)
        strength=evidence*self.idf**.8
        other=[i for i in np.argsort(-strength,kind='stable') if self.words[i] not in words and evidence[i]>=.10][:10]
        classes=[dict(name=self.labels[int(i)],prob=round(float(incidence[i]),5),
                     size=round(float(scale[i]),5),center=bool(visible[center,i]))
                 for i in priority[:10] if incidence[i]>.06]
        return dict(words=words,support=[int(v) for v in self.ids[ix[:8]]],center=int(self.ids[ix[center]]),
                    classes=classes,cues=[self.words[i] for i in other])
@lru_cache(1)
def corpus():return Corpus()
