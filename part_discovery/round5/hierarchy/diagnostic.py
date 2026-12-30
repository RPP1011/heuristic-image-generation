"""Use a spatial shuffle on train windows to check dependence on local arrangement."""
import json
import numpy as np
from round5.hierarchy import run
from round5.shared import data


def main():
    state = run.load()
    rng = np.random.default_rng(76301)
    imgs,boxes = data('train')
    selected = rng.choice(len(imgs),size=8192,replace=False)
    local_ids = run.all_words(state,imgs[selected])
    shuffled = rng.permuted(local_ids,axis=1)
    np.testing.assert_array_equal(np.sort(local_ids),np.sort(shuffled))
    ids,scores = run.assign_words(state,local_ids)
    ids_shuffled,scores_shuffled = run.assign_words(state,shuffled)
    with np.load(run.HERE/'train.npz') as f:
        train = f['ids']
    pairs = train.astype('i8')*(1+int(boxes[:,0].max())) + boxes[:,0]
    distinct = np.bincount(train[np.unique(pairs,return_index=True)[1]],minlength=run.K)
    counts = np.bincount(train,minlength=run.K)
    result = dict(train_windows=len(train),occupied=int(np.count_nonzero(counts)),
                  clusters_with_20_distinct_photos=int((distinct>=20).sum()),
                  window_counts_min_median_max=[int(counts.min()),float(np.median(counts)),int(counts.max())],
                  photo_counts_min_median_max=[int(distinct.min()),float(np.median(distinct)),int(distinct.max())],
                  shuffle_seed=76301,shuffle_windows=len(selected),
                  mean_score=float(scores.mean()),mean_score_shuffled=float(scores_shuffled.mean()),
                  fraction_ids_changed=float(np.mean(ids!=ids_shuffled)),
                  fraction_score_dropped=float(np.mean(scores>scores_shuffled)))
    text = json.dumps(result,indent=2)
    print(text)
    (run.HERE/'diagnostic.json').write_text(text+'\n')


if __name__ == '__main__':
    main()
