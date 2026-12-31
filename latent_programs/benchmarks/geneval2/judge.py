"""Run pinned, unmodified GenEval 2 scoring on disjoint contiguous input files."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from PIL import Image

from benchmarks.geneval2.audit import audit
from benchmarks.geneval2.prepare import ROOT, get_data

REV = "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
LOG = Path("benchmarks/geneval2/programs.jsonl")
SHA = "03ff1ab4db281eabebf18b9403410dbc89604781a07a80c539ce12e30f1e38ea"


def verify(rows):
    paths = json.loads((ROOT / "image_paths.json").read_text())
    if (
        hashlib.sha256(LOG.read_bytes()).hexdigest() != SHA
        or len(rows) != len(paths)
        or len(rows) != 800
    ):
        raise ValueError("Unexpected dataset or program log")
    records = map(json.loads, LOG.read_text().splitlines())
    for i, (r, p) in enumerate(zip(rows, records, strict=True)):
        f = Path(paths[r["prompt"]])
        if p["id"] != i or f != ROOT / "images" / f"{i:04d}.png":
            raise ValueError(f"Image mapping {i}")
        with Image.open(f) as im:
            if (
                im.mode != "RGB"
                or im.size != (1024, 1024)
                or hashlib.sha256(im.tobytes()).hexdigest() != p["rgb_sha256"]
            ):
                raise ValueError(f"Pixel mismatch at {i}")
    print("Verified all 800 images against the frozen log", flush=True)


def boundaries(rows, n):
    """Balance work by question count. No questions go to the generator."""
    if not 1 <= n <= len(rows):
        raise ValueError("invalid number of shards")
    counts = [0]
    for row in rows:
        counts.append(counts[-1] + len(row["vqa_list"]))
    cuts = [0]
    for k in range(1, n):
        cuts.append(
            min(
                range(cuts[-1] + 1, len(rows) - (n - k) + 1),
                key=lambda i: abs(counts[i] * n - counts[-1] * k),
            )
        )
    return list(zip(cuts, cuts[1:] + [len(rows)]))


def run(folder, rows, n):
    hf = Path(os.environ["HF_HOME"])
    ref = hf / "hub/models--Qwen--Qwen3-VL-8B-Instruct/refs/main"
    if ref.read_text().strip() != REV:
        raise ValueError("Judge revision mismatch")
    env = dict(
        os.environ,
        HF_HUB_OFFLINE="1",
        OMP_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="1",
        TOKENIZERS_PARALLELISM="false",
    )
    folder.mkdir()
    manifest = {
        "judge": REV,
        "shards": [],
        "start": time.time(),
        "programs_sha256": SHA,
    }
    children = []
    for j, (start, end) in enumerate(boundaries(rows, n)):
        sub = folder / f"job{j}"
        sub.mkdir()
        source = sub / "input.jsonl"
        source.write_text("".join(json.dumps(r) + "\n" for r in rows[start:end]))
        cmd = [
            sys.executable,
            "-u",
            str(ROOT / "evaluation.py"),
            "--benchmark_data",
            str(source),
            "--image_filepath_data",
            str(ROOT / "image_paths.json"),
            "--method",
            "soft_tifa_gm",
            "--output_file",
            str(sub / "scores.json"),
        ]
        with (sub / "judge.log").open("wb") as stream:
            process = subprocess.Popen(
                cmd, stdout=stream, stderr=subprocess.STDOUT, env=env
            )
        children.append(process)
        manifest["shards"].append(
            {
                "start": start,
                "end_exclusive": end,
                "questions": sum(len(r["vqa_list"]) for r in rows[start:end]),
                "command": cmd,
            }
        )
    info = folder / "manifest.json"
    info.write_text(json.dumps(manifest, indent=2) + "\n")
    statuses = [p.wait() for p in children]
    manifest.update(exit_codes=statuses, end=time.time())
    info.write_text(json.dumps(manifest, indent=2) + "\n")
    if any(statuses):
        raise RuntimeError(f"Judge failed {statuses}")


def merge(folder, rows, n):
    combined = []
    for j, (start, end) in enumerate(boundaries(rows, n)):
        sub = folder / f"job{j}"
        if (
            list(map(json.loads, (sub / "input.jsonl").read_text().splitlines()))
            != rows[start:end]
        ):
            raise ValueError("Shard order mismatch")
        values = json.loads((sub / "scores.json").read_text())
        report = audit(rows[start:end], values)
        official = float(
            (sub / "judge.log").read_text().rsplit("Score: ", 1)[-1].strip()
        )
        if abs(official - report["soft_tifa_gm"]) > 1e-8:
            raise ValueError(f"Scorer disagreement at job {j}")
        combined.extend(values)
    result = audit(rows, combined)
    (ROOT / "scores.json").write_text(json.dumps(combined) + "\n")
    (ROOT / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--folder", type=Path, default=ROOT / "official")
    parser.add_argument("--merge-only", action="store_true")
    args = parser.parse_args()
    rows = get_data()
    verify(rows)
    if not args.merge_only:
        run(args.folder, rows, args.workers)
    merge(args.folder, rows, args.workers)
