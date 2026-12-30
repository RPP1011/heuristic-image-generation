# Reproducing the vector experiment

Run from the directory containing this file. Use Python 3.10 on Linux. For the archive analysis, the only Python package needed is NumPy. The script reads the earlier score archive from the parent directory and checks prompt, source and seed alignment. For the optional caption diagnostic use Node 20+.

```sh
python -m pip install numpy==2.2.6
python audit.py
python build.py --extract
node coverage.cjs
```

For browser tests use a system installation of chromium-headless-shell or install Chromium via Playwright. The experiment used Chromium 156.0.8078.159 and the DejaVu Sans font for the figure.

```sh
python -m pip install -r ../requirements.txt pillow==12.3.0 playwright==1.66.1
python -m playwright install chromium
python check_studio.py
python render.py
```

For a new fit and the mask and source controls, download COCO using the existing bank builder. It writes to the current directory. Exact refitting and the source controls depend on the same images and the OpenCV version. The model file used by the CLI and default studio remains unchanged unless you explicitly run `python build.py --pack`.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python ../bank.py
python ../fit.py
python learn.py
python attribute.py
python build.py --local
```

For fresh GenEval results use a CUDA-capable host. The two setup scripts download public GenEval metadata, evaluator code and external judge weights. The judge has its own Python environment. Compare download hashes against weights.log in the archive before comparing new results. The single, shape and all runs use the bundled fit if extracted, or the local one if refitted. The supplementary controls require the bank and fit described above. The paired run verifies that the reconstructed first swap is byte-identical to the original first PNG.

```sh
bash ../prepare_judge.sh
bash ../evaluator.sh
python render.py --run single
python render.py --run shape
python render.py --run all
python novelty.py
python pairs.py
python originals.py
python samples.py
bash ../score.sh single shape all intact swapped original
python audit.py --local
```

The original run overlapped some evaluation and diagnostic commands. The renderer never consumes the evaluator's labels, intermediate features or scores. Software versions, download hashes, individual programs and evaluator outputs are retained with the results. The complete training photos and generated PNG directories are excluded.
