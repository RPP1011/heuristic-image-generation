set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python sheets.py

mkdir -p archive previews
gzip -nc strips.tar |split -b 490000 -d --additional-suffix=.chunk - previews/p
tar czf - scores.json reference_run.jsonl ref.log hashes.txt run.log traces.jsonl detections.json |split -b490000 -d --additional-suffix=.chunk - archive/a
python build.py
sha256sum relief*.html
python smoke.py
python check.py
sprint/bin/python similarity.py
sprint/bin/python time_reference.py
python sample.py --replay
python subjects.py
python review.py
python analyze.py
python joint.py
echo DONE
