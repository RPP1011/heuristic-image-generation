set -e
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python tables.py
root=$PWD
for d in tables tables/observed;do
 (cd "$d"
 "$root/sprint/bin/python" "$root/../relations/score.py"
 "$root/sprint/bin/python" "$root/detect.py"
 mkdir -p archive
 tar czf - scores.json traces.jsonl detections.json contacts.json |split -b490000 -d --additional-suffix=.chunk - archive/t)
done
echo DONE
