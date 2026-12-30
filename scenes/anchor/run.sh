set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python build.py --studio-only
sha256sum anchor*.html
python batch.py
if [ "${WAIT_REFERENCE:-0}" = 1 ]; then
    until grep -q DONE setup.log; do sleep 2; done
fi
(set -o pipefail;cd out && sha256sum {gather,site,light,shadow,anchor,reference}/*.png | LC_ALL=C sort -k2)>hashes.txt
test "$(wc -l <hashes.txt)" -eq 1152
sprint/bin/python score.py
python sheets.py
mkdir -p archive previews
gzip -nc strips.tar |split -b 470000 -d --additional-suffix=.chunk - previews/p
tar czf - scores.json reference_run.jsonl ref.log hashes.txt traces.jsonl |split -b470000 -d --additional-suffix=.chunk - archive/a
python build.py
sha256sum anchor*.html
echo DONE
