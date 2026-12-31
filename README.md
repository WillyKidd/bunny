# BUNNY: Progressive Execution of Video Selection LIMIT Queries

Bunny is an executor for video selection LIMIT queries, which ask for any `K` distinct
verified matching videos. Given an upstream order, Bunny combines
**inter-video exploration** (sparsely scoring new candidates) with
**intra-video refinement** (scoring more frames and verifying selected ones).
The examples compare Ordered Scan, Bunny-E, Bunny-R, and Bunny.

![Bunny system overview: exploration, refinement, and the priority queue](docs/bunny-overview.png)

## Try a query

| Dataset | What you need | What runs |
| --- | --- | --- |
| [V3C1](src/evaluation/v3c1/README.md) | V3C1 videos and a Qwen endpoint | CLIP scores frames and Qwen verifies candidate matches. |
| [Charades](src/evaluation/charades/README.md) | Extracted frames and Action Genome annotations | CLIP scores frames. Action Genome annotations provide verification outcomes; no VLM is needed. |
| [YouTube-8M](src/evaluation/yt8m/README.md) | Cached detections and verification outcomes (included) | No model inference. The CPU replay reports modeled cost. |

For a CPU-only quickstart, use YouTube-8M. The repo includes everything you
need to run warm-up and queries without model weights or a model server.

Queries and upstream orders are included for all three datasets. Warm-up fits
the eventual-success model and, for CLIP, collects the reference frames for
score normalization. The examples use the exploration parameter in each
dataset's config. Each evaluation query saves the accepted video IDs and
per-method stats as JSON.

## Find the algorithm

[Executor](src/bunny/executor.py) &rarr; [VideoProcessor](src/evaluation/charades/processor.py) &rarr; [Scorer / Verifier](src/bunny/operators/__init__.py) &rarr; [Dataset](src/evaluation/charades/data.py)

- **Executor:** Explore new candidates or refine an unresolved video? Start with `progressive()` for Algorithm 1.
- **VideoProcessor:** Which frames should we score or verify at the next processing stage?
- **Scorer / Verifier:** What are the frame scores and verification outcomes?
- **Dataset:** Where are the frames and prepared inputs?

The executor lives in [`src/bunny`](src/bunny); the dataset-specific pieces
live in [`src/evaluation`](src/evaluation). See the
[Charades runner](src/evaluation/charades/experiment.py) for how they fit together.
