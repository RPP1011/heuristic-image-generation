#!/bin/bash
# Keep per-image data with browser timings, including failed captions.
set -eu
tar czf results.tgz predict.jsonl full_coded.jsonl repeat.jsonl coarse.jsonl coded.jsonl scramble.jsonl \
  reference_run.jsonl *_draws.json reuse.json pool_sources.json caption_scores.json memory.json \
  batch.log coded.log compare.log score.log judge2.log weights.log train.log check.log reuse.log runtime.log study.log
