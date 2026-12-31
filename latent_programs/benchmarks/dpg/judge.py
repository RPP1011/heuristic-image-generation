"""Stage a pinned mPLUG checkpoint and run unmodified ELLA on one GPU.

This controller uses the generator's Python >=3.10. Only the child process
runs the legacy judge environment. No download or inference on import.
"""

import argparse
import csv
import hashlib
import json
import os
import subprocess
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlencode
from urllib.request import urlopen

from PIL import Image

from benchmarks.dpg.audit import audit, graph, missing
from benchmarks.dpg.prepare import ROOT, SIDE, inputs

MODEL = "damo/mplug_visual-question-answering_coco_large_en"
REVISION = "d4017fd3d07468f4bd07a55c5c87ebee72876452"
FILES = {
    "config.yaml": (
        813,
        "ee1ca8b27e5e94b6b3a24d6101c9f9670e30e1808028de9f7fb66eedacfac9bc",
    ),
    "config_bert.json": (
        644,
        "1d4d732051a51834b335cbb84ba8ecb809d4db8206facef1e1a8a114cea4433d",
    ),
    "configuration.json": (
        1370,
        "d4fd409ce7a5982ae7abdc80b04316734d5d95b7edfb898d6bf19f371d22a29b",
    ),
    "vocab.txt": (
        231508,
        "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
    ),
    "pytorch_model.bin": (
        2989186229,
        "702b1fcb760b1a2bb4ab7f7b0d6f540aad438716f9fdb602f85e121d5a371332",
    ),
}


def verify(stream, name, sink=None):
    size, expected = FILES[name]
    digest = hashlib.sha256()
    seen = 0
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        seen += len(block)
        if seen > size:
            raise ValueError(f"Oversized response for {name}")
        digest.update(block)
        if sink is not None:
            sink.write(block)
    if seen != size or digest.hexdigest() != expected:
        raise ValueError(f"Size or SHA-256 mismatch for {name}")


def checkpoint(folder, fetch=False):
    """Never replace a preexisting damaged checkpoint or expose a partial file."""
    if fetch:
        folder.mkdir(parents=True, exist_ok=True)
    extras = {p.name for p in folder.iterdir()} - FILES.keys()
    if extras:
        raise ValueError(f"Unexpected files in model folder: {sorted(extras)}")
    for name in FILES:
        path = folder / name
        if path.is_symlink():
            raise ValueError(f"Unexpected symlink: {path}")
        if path.exists() or not fetch:
            with path.open("rb") as source:
                verify(source, name)
        else:
            query = urlencode({"Revision": REVISION, "FilePath": name})
            url = f"https://modelscope.ai/api/v1/models/{MODEL}/repo?{query}"
            # Only publish a complete verified download on the same filesystem.
            with NamedTemporaryFile(dir=folder.parent) as tmp:
                with urlopen(url, timeout=180) as source:
                    verify(source, name, tmp)
                tmp.flush()
                os.link(tmp.name, path)
        print("Verified", name, flush=True)


def grids(folder, ids, records):
    """Check the grids against the committed program log before spending GPU time."""
    if set(folder.iterdir()) != {folder / f"{key}.png" for key in ids}:
        raise ValueError("Missing or extra files in the grid folder")
    for key in ids:
        with Image.open(folder / f"{key}.png") as image:
            if (
                image.mode != "RGB"
                or image.size != (2 * SIDE, 2 * SIDE)
                or image.format != "PNG"
            ):
                raise ValueError(f"Wrong grid format: {key}")
            if hashlib.sha256(image.tobytes()).hexdigest() != records[key]:
                raise ValueError(f"Grid RGB mismatch: {key}")


def replay(folder):
    """Independently recheck the published single-grid record without any model."""
    inputs()
    with (ROOT / "dpg_bench/dpg_bench.csv").open(newline="") as fp:
        questions = graph(csv.DictReader(fp))
    key = min(set(questions) - missing(questions))
    with (
        (folder / "results_detail.txt").open() as detail,
        (folder / "results.txt").open() as summary,
    ):
        report = audit({key: questions[key]}, detail, summary)
    recorded = json.loads((folder / "audit.json").read_text())
    if (
        not recorded["smoke_only"]
        or recorded["checkpoint"] != REVISION
        or any(recorded[k] != v for k, v in report.items())
    ):
        raise ValueError("Smoke transcript does not match its audit")
    validate_keys((folder / "judge.txt").read_text())
    print("Replayed", report["answers"], "answers for grid", key)


def validate_keys(log):
    if log.splitlines().count("<All keys matched successfully>") != 1:
        raise ValueError("Missing or incompatible checkpoint keys")


def run(python, smoke):
    prompts = inputs()
    with (ROOT / "dpg_bench/dpg_bench.csv").open(newline="") as fp:
        questions = graph(csv.DictReader(fp))
    if set(questions) != set(prompts):
        raise ValueError("Mismatched prompt IDs")
    images = ROOT / "images"
    archive = Path(__file__).parent
    data = (archive / "programs.jsonl").read_bytes()
    manifest = json.loads((archive / "manifest.json").read_bytes())
    if hashlib.sha256(data).hexdigest() != manifest["log_sha256"]:
        raise ValueError("Changed program log")
    records = {
        row["id"]: row["rgb_sha256"] for row in map(json.loads, data.splitlines())
    }
    if set(records) != set(prompts):
        raise ValueError("Mismatched program IDs")
    output = ROOT / ("smoke" if smoke else "judge")
    if smoke:
        key = min(set(questions) - missing(questions))
        questions = {key: questions[key]}
        output.mkdir()
        images = output / "images"
        images.mkdir()
        (images / f"{key}.png").symlink_to((ROOT / "images" / f"{key}.png").resolve())
    grids(images, questions, records)
    if not smoke:
        output.mkdir()

    result = output / "results.txt"
    command = [
        str(python.absolute()),
        "dpg_bench/compute_dpg_bench.py",
        "--image-root-path",
        str(images.resolve()),
        "--resolution",
        str(SIDE),
        "--pic-num",
        "4",
        "--vqa-model",
        "mplug",
        "--res-path",
        str(result.resolve()),
    ]
    env = dict(
        os.environ,
        ACCELERATE_MIXED_PRECISION="fp16",
        HF_HUB_OFFLINE="1",
        PYTHONHASHSEED="0",
        PYTHONUNBUFFERED="1",
        PYTHONNOUSERSITE="1",
    )
    with (output / "judge.log").open("x") as log:
        subprocess.run(
            command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True
        )
    prefix = "load checkpoint from "
    with (output / "judge.log").open() as log:
        loaded = [
            (ROOT / line.removeprefix(prefix).strip()).resolve()
            for line in log
            if line.startswith(prefix)
        ]
    if loaded != [(ROOT / MODEL / "pytorch_model.bin").resolve()]:
        raise ValueError(f"Unexpected checkpoint path in judge log: {loaded}")
    validate_keys((output / "judge.log").read_text())
    # ELLA catches per-grid exceptions, so exit code zero is insufficient.
    with result.open() as summary, (output / "results_detail.txt").open() as details:
        report = audit(questions, details, summary)
    report.update(smoke_only=smoke, checkpoint=REVISION, command=command)
    (output / "audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(output / "audit.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["fetch", "verify", "smoke", "score", "replay"])
    parser.add_argument("--python", type=Path, help="Path to the judge venv's Python")
    opts = parser.parse_args()
    if opts.mode == "replay":
        replay(Path(__file__).parent / "smoke")
        raise SystemExit(0)
    if opts.mode in {"smoke", "score"} and not opts.python:
        parser.error("Scoring requires --python")
    checkpoint(ROOT / MODEL, fetch=opts.mode == "fetch")
    if opts.mode in {"smoke", "score"}:
        run(opts.python, smoke=opts.mode == "smoke")
