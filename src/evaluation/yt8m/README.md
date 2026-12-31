# YouTube-8M

## What you need

Python 3.10+ and a CPU. The [data directory](data/) includes the clip metadata,
YOLO11s detections, and cached verification outcomes from Qwen2.5-VL-7B.
Warm-up and query execution use those files; you do not need videos, model
weights, a GPU, or a model server.

## Run one query

From the repo root, run warm-up and try query 1 (airplane) with PAINE as the
upstream order:

```sh
python -m pip install -e '.[yt8m-evaluation,calibration]'
bunny-yt8m --data-root src/evaluation/yt8m/data --calibrate
bunny-yt8m --data-root src/evaluation/yt8m/data --query 1
```

## What you get

```text
ordered_scan: 20/20 results, 19000 YOLO frames, 222 verifier calls, cost 24350.20
bunny: 20/20 results, 8488 YOLO frames, 180 verifier calls, cost 12826.00
```

The full output compares all four methods. Warm-up writes `calibration.json`
in the data directory. The query saves accepted clip IDs and per-method
stats to `src/evaluation/yt8m/data/results/paine/1_k20.json`. Modeled cost
is reported in units of one frame scored by YOLO11s, not seconds.

Try another ID from [`queries.json`](data/queries.json) or pass a different
[`--orders` file](data/upstream_order/). Edit [`config.json`](data/config.json) to
change settings such as the result limit.

Only the optional timing mode (`--time`) runs YOLO11s and calls Qwen. For that
mode, bring extracted frames, YOLO weights, and a Qwen endpoint. The cached
outputs still guide execution; the model calls measure processing time on
the frames reached by each method.
