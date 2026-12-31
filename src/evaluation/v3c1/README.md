# V3C1

## What you need

- Request the raw whole videos using the [NIST TRECVID data agreement](https://www-nlpir.nist.gov/projects/trecvid/trecvid.data.html). Keep the original video IDs in the MP4 filenames.
- Use Python 3.10+. Extracting keyframes runs on the CPU and needs no models. Live warm-up and queries use CLIP-B/32 for scoring and Qwen2.5-VL-7B for verification.
- The example runs CLIP and Qwen on separate GPUs. If you already have a Qwen endpoint, skip starting the local server and set `--api-base` on the two live commands.

## Run one query

In a separate terminal and Python environment with
[vLLM installed](https://docs.vllm.ai/en/stable/getting_started/installation/),
start the verifier:

```sh
CUDA_VISIBLE_DEVICES=0 vllm serve Qwen/Qwen2.5-VL-7B-Instruct \
  --host 127.0.0.1 --port 8000 --max-model-len 8192 --no-enable-prefix-caching
```

From the repo root, the example looks for your downloaded MP4s in
`data/v3c1/videos/`. If they already live elsewhere, set `VIDEOS` to that
directory instead. Then extract keyframes, run warm-up, and try query 618
(a coral reef underwater) with the 1-frame upstream order:

```sh
python -m pip install -e '.[v3c1-live]'
V3C1_ROOT="$PWD/data/v3c1"
VIDEOS="$V3C1_ROOT/videos"
export CUDA_VISIBLE_DEVICES=1
bunny-v3c1 extract-frames --data-root "$V3C1_ROOT" --videos "$VIDEOS"
bunny-v3c1 calibrate --data-root "$V3C1_ROOT" --live
bunny-v3c1 run --data-root "$V3C1_ROOT" --query 618 --live
```

Extraction reads MP4s in `VIDEOS` or one level below it. Bunny writes
keyframes, calibration, and results under `V3C1_ROOT`; change it if you need
more disk space. The default Qwen endpoint is `http://127.0.0.1:8000/v1`.

## What you get

The CLI reports modeled cost and measured model-processing time for scoring
and verification on extracted keyframes. Here is Bunny's output from a small
test run of query 618:

```text
bunny: 2/2 results, 193 CLIP frames, 2 verifier calls, cost 260.18
  CLIP 0.81s + Qwen 0.21s = 1.02s
```

With the defaults, accepted video IDs and execution steps are saved to
`$V3C1_ROOT/live_results/618_k20.json`. Try another ID from
[`queries.json`](data/queries.json) or add `--explain` to see the first few
execution steps. To change settings, copy [`config.json`](data/config.json)
to your data directory and edit it.

For a small subset of V3C1, lower `warmup_k` and `k` in the local config
and keep queries with enough matches in a local copy of `queries.json`.
Calibration needs both matching and nonmatching videos.
