set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python build.py --studio-only
sha256sum stroke*.html
python batch.py
(cd out && sha256sum */*.png)>hashes.txt
sprint/bin/python score.py
python sheets.py
mkdir -p archive previews
gzip -nc strips.tar |split -b 470000 -d --additional-suffix=.chunk - previews/p
tar czf - scores.json reference_run.jsonl ref.log hashes.txt traces.jsonl prior_credits.json |split -b470000 -d --additional-suffix=.chunk - archive/a
python build.py
sha256sum stroke*.html
echo DONE
