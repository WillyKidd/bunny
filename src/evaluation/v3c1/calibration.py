"""Fit V3C1's success model and initial prior on warm-up queries."""

from __future__ import annotations

from dataclasses import asdict

from bunny.operators.scoring import PreparedClipScorer

from ..calibration import (
    collect_warmup,
    fit_rank_prior,
    fit_warmup,
    live_warmup_embeddings,
)
from ..runner import write_json
from .data import QueryScores, V3C1Data
from .experiment import execution_config, make_processor
from .live import LiveModels


def calibrate(data: V3C1Data, *, live: LiveModels | None = None) -> dict:
    """Fit from raw warm-up observations using the frames reached as reference."""
    queries = _warmup_queries(data)
    config = execution_config(data, warmup=True)
    orders = {}
    vectors = (
        {q: live.descriptions(data.queries.warmup[q]) for q in queries} if live else {}
    )
    load = live_warmup_embeddings(live.encoder, live.image) if live else None

    def raw_query(query: str):
        scores = QueryScores(
            data, query, raw=True, description_vectors=vectors.get(query)
        )
        orders[query] = scores.upstream_video_ids
        if live is not None and load is not None:
            return scores.upstream_video_ids, make_processor(
                scores,
                scorer=PreparedClipScorer(vectors[query], load),
                verifier=live.verifier(data.query_text(query)),
            )
        return scores.upstream_video_ids, make_processor(scores)

    frames, traces = collect_warmup(queries, raw_query, config)
    data.save_reference(frames, load)
    bunny, states = fit_warmup(
        traces,
        lambda query: (
            QueryScores(data, query, description_vectors=vectors.get(query)).percentile
        ),
        epsilon=1e-5,
    )
    prior = data.config.get("initial_prior")
    completed = sum(len(trace.outcomes) for trace in traces.values())
    output = {
        "reference_mode": "warmup",
        "bunny_model": asdict(bunny),
        "warmup_queries": queries,
        "warmup_k": config.k,
        "bootstrap_tau": config.tau,
        "completed_videos": completed,
        "states": states,
        "reference_frames": len(data.reference_embeddings),
        "reference_sha256": data.reference_digest(),
        "initial_prior": prior or fit_rank_prior(orders, traces),
        "tau": config.tau,
    }
    write_json(data.calibration_path, output)
    print(
        f"Fitted {data.calibration_path} from {completed} completed videos", flush=True
    )
    return output


def _warmup_queries(data: V3C1Data) -> list[str]:
    if not data.queries.warmup:
        raise ValueError("query registry has no warm-up queries")
    return list(data.queries.warmup)
