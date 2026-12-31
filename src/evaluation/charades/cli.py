"""Prepare Charades, calibrate CLIP, or run LIMIT queries."""

from __future__ import annotations

import argparse
import hashlib
import json
from functools import partial
from pathlib import Path

import numpy as np

from bunny import Policy
from bunny.operators.scoring import ClipEncoder

from ..calibration import live_warmup_embeddings
from ..cli import print_summary
from ..config import execution_settings, load_config
from ..queries import QueryRegistry
from ..runner import write_json
from ..upstream import load_orders, order_for_query
from .calibration import (
    CharadesCalibration,
    calibrate_clip,
    input_digests,
    reference_file,
)
from .data import CLIP_MODEL, CharadesData, load_frame, positive_frames
from .experiment import compare_query
from .prepare import prepare_embeddings
from .timing import Timing

DATA = Path(__file__).with_name("data")


def prepare(args: argparse.Namespace) -> None:
    prepare_embeddings(
        annotations_db=args.annotations_db,
        frames=args.frames or args.data_root / "frames",
        output=args.output or args.data_root / "prepared",
        clip_model=args.clip_model,
        device=args.device,
        batch_size=args.batch_size,
        limit_videos=args.limit_videos,
        force=args.force,
    )


def _cached_query_vector(data: CharadesData, query: dict) -> np.ndarray | None:
    key = query["id"]
    return data.query_vectors.get(
        key, data.query_vectors.get(query.get("cache_key", key))
    )


def _query_vector(
    data: CharadesData, encoder: ClipEncoder | None, query: dict
) -> np.ndarray:
    if (vector := _cached_query_vector(data, query)) is not None:
        return vector
    if encoder is None:
        raise ValueError(f"missing prepared CLIP text vector for {query['id']}")
    return encoder.texts([query["text"]])[0]


def _load_data(args: argparse.Namespace) -> CharadesData:
    prepared = None if args.live else args.prepared or args.data_root / "prepared"
    return CharadesData(prepared, args.annotations_db)


def _default_calibration(args: argparse.Namespace) -> Path:
    return args.data_root / ("live_calibration.json" if args.live else "calibration.json")


def calibrate(args: argparse.Namespace) -> None:
    settings = load_config(args.data_root, DATA / "config.json")
    data = _load_data(args)
    output = args.output or _default_calibration(args)
    registry = QueryRegistry.load(args.queries)
    queries = registry.warmup
    if not queries:
        raise ValueError("query registry has no warm-up queries")
    orders = load_orders(args.orders, data.video_ids)
    prior = settings.get("initial_prior")
    if prior and prior["kind"] == "constant" and "p" in prior:
        prior = {"kind": "constant", "probability": prior["p"]}
    encoder = (
        None
        if all(
            _cached_query_vector(data, query) is not None for query in queries.values()
        )
        else ClipEncoder(data.clip_model, args.device)
    )
    load_embeddings = None
    if args.live:
        assert encoder is not None
        frames = args.frames or args.data_root / "frames"
        load_embeddings = live_warmup_embeddings(encoder, partial(load_frame, frames))
    fitted = calibrate_clip(
        data,
        tuple(queries),
        lambda q: _query_vector(data, encoder, queries[q]),
        lambda q: positive_frames(args.annotations_db, queries[q]),
        orders=orders,
        prior=prior,
        config=execution_settings(settings, warmup=True),
        verifier_cost=settings["verifier_cost"],
        reference_path=reference_file(output, live=args.live),
        load_embeddings=load_embeddings,
    )
    fitted["inputs"] = input_digests(data, args.orders, args.queries)
    write_json(output, fitted)
    print(f"Saved {output}", flush=True)


def _select_queries(query_id: str, registry: QueryRegistry) -> list[dict]:
    if query_id == "all":
        if not registry.evaluation:
            raise ValueError("query registry has no evaluation queries")
        return list(registry.evaluation.values())
    query = registry.entries.get(query_id)
    if query is None:
        raise ValueError(f"no query matches {query_id!r}")
    return [query]


def _run_settings(
    args: argparse.Namespace, data: CharadesData, calibration: Path, settings: dict
) -> dict:
    # Two subsets can share the same query, K and scoring mode but have different orders.
    inputs = hashlib.sha256()
    paths = [args.queries, calibration, args.orders]
    if data.prepared is not None:
        paths.insert(0, data.prepared / "manifest.json")
        paths.insert(-1, reference_file(calibration, live=False))
        if (query_vectors := data.prepared / "query_vectors.npz").exists():
            paths.append(query_vectors)
    for path in paths:
        inputs.update(path.read_bytes())
    return {
        "k": settings["k"],
        "cohort_size": settings["cohort_size"],
        "tau": settings["tau"],
        "verifier_cost": settings["verifier_cost"],
        "scoring_mode": "online_clip" if args.live else "prepared",
        "reference_mode": "warmup_rank_only",
        "input_digest": inputs.hexdigest(),
    }


def _resume(output: Path, settings: dict, queries: list[dict]) -> list[dict]:
    """Each atomic checkpoint contains four rows per finished query, in order."""
    if not output.exists():
        return []
    previous = json.loads(output.read_text())
    if any(previous.get(key) != value for key, value in settings.items()):
        raise ValueError(
            "different inputs or execution settings; choose a new --output"
        )
    rows = previous["results"]
    completed = previous["queries_completed"]
    expected = [(q["id"], p.value) for q in queries[:completed] for p in Policy]
    if (
        completed > len(queries)
        or [(r["query"], r["method"]) for r in rows] != expected
    ):
        raise ValueError("incomplete or mismatched checkpoint; choose a new --output")
    return rows


def run(args: argparse.Namespace) -> None:
    """Run one query at a time, saving all four methods together."""
    settings = load_config(args.data_root, DATA / "config.json")
    config = execution_settings(settings)
    verifier_cost = settings["verifier_cost"]
    registry = QueryRegistry.load(args.queries)
    query_id = registry.input_ids.get(args.query, args.query)
    calibration_path = args.calibration or _default_calibration(args)
    if not calibration_path.is_file():
        command = "bunny-charades calibrate" + (" --live" if args.live else "")
        raise ValueError(f"No model at {calibration_path}; run '{command}' first")
    data = _load_data(args)
    if query_id == "all" and not data.complete_collection:
        raise ValueError("run all requires the full 9,601-video collection")
    queries = _select_queries(query_id, registry)
    suffix = "_warmup_online" if args.live else "_warmup"
    output = args.output or args.data_root / "results" / (
        f"{query_id}_k{config.k}_lambda{verifier_cost:g}{suffix}.json"
    )
    checkpoint = _run_settings(args, data, calibration_path, settings)
    results = _resume(output, checkpoint, queries)
    completed = len(results) // len(Policy)
    if completed == len(queries):
        print_summary(results, [q["id"] for q in queries])
        return

    orders = load_orders(args.orders, data.video_ids)
    calibration = CharadesCalibration.load(
        calibration_path,
        data,
        input_digests(data, args.orders, args.queries),
        verifier_cost,
    )
    need_encoder = args.live or any(
        _cached_query_vector(data, q) is None for q in queries[completed:]
    )
    encoder = ClipEncoder(data.clip_model, args.device) if need_encoder else None
    timing = None
    if args.live:
        assert encoder is not None
        timing = Timing(encoder, args.frames or args.data_root / "frames")
        timing.warm_up(data)

    for number, query in enumerate(queries[completed:], start=completed + 1):
        vector = _query_vector(data, encoder, query)
        rows = compare_query(
            data,
            query["id"],
            vector,
            order_for_query(orders, query["id"]),
            positive_frames(args.annotations_db, query),
            calibration,
            config=config,
            verifier_cost=verifier_cost,
            timing=timing,
        )
        results.extend(rows)
        write_json(
            output, {**checkpoint, "queries_completed": number, "results": results}
        )
        print(f"Ran {number}/{len(queries)} queries: {query['id']}", flush=True)

    print_summary(results, [q["id"] for q in queries])


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    preparation = commands.add_parser(
        "prepare", help="encode downloaded Charades frames"
    )
    preparation.add_argument("--frames", type=Path, help="Override data-root/frames")
    preparation.add_argument("--output", type=Path, help="Override data-root/prepared")
    preparation.add_argument("--clip-model", default=CLIP_MODEL)
    preparation.add_argument(
        "--batch-size", type=int, default=32, help="CLIP image batch size"
    )
    preparation.add_argument(
        "--limit-videos", type=int, help="Encode only this many videos for a smoke test"
    )
    preparation.add_argument(
        "--force", action="store_true", help="Rebuild existing frame embeddings"
    )
    calibration = commands.add_parser(
        "calibrate", help="build the CLIP reference and fit the model"
    )
    execution = commands.add_parser("run", help="run each query with all four methods")
    for command in (preparation, calibration, execution):
        command.add_argument("--data-root", type=Path, required=True)
        command.add_argument(
            "--annotations-db", type=Path, help="Override data-root/annotations.duckdb"
        )
        command.add_argument(
            "--device", default="cuda", help="CLIP device (default: cuda)"
        )
    for command in (calibration, execution):
        command.add_argument(
            "--live",
            action="store_true",
            help="Use CLIP on frames instead of prepared embeddings; time query runs",
        )
        command.add_argument(
            "--frames", type=Path, help="Override data-root/frames for live CLIP"
        )
        command.add_argument(
            "--prepared", type=Path, help="Override data-root/prepared"
        )
        command.add_argument(
            "--queries",
            type=Path,
            default=DATA / "queries.json",
            help="Override the bundled query registry",
        )
        command.add_argument(
            "--orders",
            type=Path,
            default=DATA / "upstream_order" / "one_frame.parquet",
            help="Upstream order Parquet file (default: shipped one-frame order)",
        )

    calibration.add_argument(
        "--output", type=Path, help="Override the calibration JSON path"
    )
    execution.add_argument("--output", type=Path, help="Override the results JSON path")
    execution.add_argument(
        "--calibration",
        type=Path,
        help="Override the calibration JSON path",
    )
    execution.add_argument(
        "--query", required=True, help="query ID or all (218 evaluation queries)"
    )
    arguments = parser.parse_args(argv)
    arguments.annotations_db = (
        arguments.annotations_db or arguments.data_root / "annotations.duckdb"
    )
    {"prepare": prepare, "calibrate": calibrate, "run": run}[arguments.command](
        arguments
    )


if __name__ == "__main__":
    main()
