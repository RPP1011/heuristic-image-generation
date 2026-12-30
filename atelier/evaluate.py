"""Run only after locking the model. Includes a deliberately bad candidate test."""
from train import dataset,extract,draw,consider,score,discrepancy,NAMES
import numpy as np
import json
import argparse
from pathlib import Path
from sklearn.neighbors import KNeighborsClassifier

def test_bad_run(weights, valid, history):
    changes=[]
    for c, real in enumerate(valid):
        current=extract(weights,c)
        # A finite, valid sampler producing a blank frame every time.
        blank=dict(mean=np.zeros((1,784),'f'),basis=np.zeros((1,1,784),'f'),prob=np.ones(1))
        before=draw(current,64,511)
        (s,after),accepted,bad_score=consider((history[-1]['scores'][c],current),blank,real,800+c)
        assert not accepted and after is current
        np.testing.assert_array_equal(before,draw(after,64,511))
        broken=dict(blank,mean=np.full((1,784),np.nan))
        assert not consider((s,after),broken,real,800+c)[1]
        changes.append(bad_score)
    return changes

def run(data,out):
    train, valid, test=dataset(data)
    with np.load(out/'round_000.npz') as first, np.load(out/'fashion.npz') as last:
        history=json.loads(str(last['metadata']))
        results={'blank_candidate_validation':test_bad_run(last, valid, history)}
        assert (np.diff(np.array([row['scores'] for row in history]),axis=0)<=0).all()
        reference=train.reshape(-1,784)
        labels=np.repeat(np.arange(10),train.shape[1])
        knn=KNeighborsClassifier(5,algorithm='brute').fit(reference,labels)
        def agreement(samples):
            x=samples.reshape(-1,784)
            y=np.repeat(np.arange(10),samples.shape[1])
            return float(np.mean(knn.predict(x)==y))
        def nearest(samples):
            # Distances to any class. Test for exact 8-bit copies separately.
            x=np.rint(samples.reshape(-1,784)*255).astype('uint8')
            y=np.rint(reference*255).astype('uint8')
            seen={v.tobytes() for v in y}
            copies=sum(v.tobytes() in seen for v in x)
            distances=[]
            for batch in np.array_split(x,20):
                # Euclidean distance to the nearest real training image.
                a=batch.astype('f')/255
                sq=(a*a).sum(1)[:,None]+(reference**2).sum(1)-2*a@reference.T
                distances.extend(np.sqrt(np.maximum(sq.min(1),0)/784))
            return dict(exact_training_matches=copies,nearest_rmse=float(np.median(distances)))
        def stats(samples):
            a=samples.reshape(10,len(samples[0]),784)
            spread=np.sqrt(a.var(1).mean(1))
            return dict(n=int(np.prod(samples.shape[:2])),knn_label_agreement=agreement(samples),
                        rms_within_class_std=float(np.mean(spread)),**nearest(samples))
        results['held_out_real']=stats(test)
        for name,archive in [('baseline',first),('selected',last)]:
            generated=np.stack([draw(extract(archive,i),500,95000+i) for i in range(10)])
            distances=[discrepancy(x,y) for x,y in zip(generated,test)]
            results[name]=dict(mean_distance=float(np.mean(distances)),per_class=distances,
                               **stats(generated))
        results['classes']=NAMES
        results['validation']=[float(np.mean(row['scores'])) for row in history]
        results['accepted']=sum(len(row['accepted']) for row in history[1:])
        results['attempted']=10*(len(history)-1)
        text=json.dumps(results,indent=2)
        print(text)
        (out/'metrics.json').write_text(text)

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--data',type=Path,default=Path('data'))
    cli.add_argument('--out',type=Path,default=Path('run'))
    args=cli.parse_args()
    run(args.data,args.out)
