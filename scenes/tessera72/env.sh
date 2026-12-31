export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
if [ ! -f runtime/vista.py ];then python -m zipfile -e ../vista65/kit.zip runtime;fi
export PYTHONPATH="$PWD/runtime:$PWD/../motif${PYTHONPATH:+:$PYTHONPATH}"
for f in names catalog selected sources extra_sources geometry axis;do ln -sfn runtime/$f.json "$f.json";done
for f in vectors strokes;do ln -sfn ../relief60/$f.zip "$f.zip";done
ln -sfn ../parts61/parts.zip parts.zip
ln -sfn ../gesture64/poses.zip poses.zip
ln -sfn ../vista65/fields.zip fields.zip
export PYTHONPATH="$PWD:$PYTHONPATH"
python prepare.py
if [ ! -f trees.zip ] && [ -s trees.zip.00 ] && [ -s trees.zip.01 ];then
 cat trees.zip.00 trees.zip.01 >trees.zip
fi
