# Charades

## What you need

With Python 3.10+, follow [VOCAL-UDF's Charades setup](https://github.com/uwdb/VOCAL-UDF#charades)
through frame extraction and annotation database setup. Skip feature
extraction. Bunny expects `frames/` and `annotations.duckdb` in the same
Charades data directory; symlinks to the existing files work too.

The live path runs CLIP-L/14 for frame scoring. Action Genome annotations
supply the verification outcomes, so there is no VLM to set up. A GPU is
recommended for CLIP, but you can add `--device cpu` to both commands below.

## Run one query

From the repo root, replace the path below and run warm-up, then query 84
(a person touching paper or a notebook) with the default 1-frame upstream order:

```sh
python -m pip install -e '.[charades-prepare]'
CHARADES_ROOT=/path/to/charades
bunny-charades calibrate --data-root "$CHARADES_ROOT" --live
bunny-charades run --data-root "$CHARADES_ROOT" --query 84 --live
```

## What you get

The CLI reports modeled cost and model-processing time for all four methods.
In this workload, model-processing time adds measured CLIP scoring time to
simulated verification time. Here is Bunny's timing line from a small test
run of query 84:

```text
method          CLIP measured  verifier simulated  model total
bunny                    2.22                6.26         8.48
```

Times are in seconds. With the defaults, accepted video IDs and stats are
saved to `$CHARADES_ROOT/results/84_k20_lambda20_warmup_online.json`.
Try another ID from [`queries.json`](data/queries.json). To change settings,
copy [`config.json`](data/config.json) to your data directory and edit it.

For repeated cost-only runs, you can precompute frame embeddings with
`bunny-charades prepare --data-root "$CHARADES_ROOT"`, then omit `--live`
from both commands. CLIP still encodes any query text that isn't cached.
