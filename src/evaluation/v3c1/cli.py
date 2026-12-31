"""Extract V3C1 keyframes, fit warm-up models, or run LIMIT queries."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path

from ..cli import print_results, print_summary
from ..runner import write_json
from .calibration import calibrate
from .data import DEFAULT_ORDERS, QueryScores, V3C1Data
from .experiment import compare_query, load_parameters
from .extract import extract_frames
from .live import LiveModels


def run(
    data: V3C1Data,
    query: str,
    explain: bool,
    live: LiveModels | None = None,
    *,
    parameters: dict | None = None,
) -> dict:
    if parameters is None:
        parameters = load_parameters(data)
    k = data.config["k"]
    query = data.queries.input_ids.get(query, query)
    vectors = live.descriptions(data.queries.entries[query]) if live else None
    evidence = QueryScores(data, query, description_vectors=vectors)
    query = evidence.query_id
    rows = compare_query(evidence, parameters, live=live)
    print_results(rows, explain=explain)
    output = {
        "format": "bunny-v3c1-results-v1",
        "tau": float(data.config["tau"]),
        "reference_mode": "warmup",
        "results": rows,
    }
    folder = "live_results" if live else "results"
    target = data.root / folder / f"{query}_k{k}.json"
    write_json(target, output)
    print(f"Saved {target}", flush=True)
    return output


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    extraction = commands.add_parser(
        "extract-frames", help="decode catalogued keyframes from MP4s"
    )
    extraction.add_argument("--data-root", type=Path, required=True)
    extraction.add_argument(
        "--videos", type=Path, required=True, help="Directory of downloaded MP4s"
    )
    calibration = commands.add_parser(
        "calibrate", help="build the CLIP reference and fit the model"
    )
    execution = commands.add_parser("run", help="run each query with all four methods")
    for command in (calibration, execution):
        command.add_argument("--data-root", type=Path, required=True)
        command.add_argument(
            "--live", action="store_true", help="Use extracted frames and live models"
        )
        command.add_argument(
            "--device", default="cuda", help="Live CLIP device (default: cuda)"
        )
        command.add_argument(
            "--api-base",
            default="http://127.0.0.1:8000/v1",
            help="Live Qwen endpoint, including /v1",
        )
        command.add_argument(
            "--orders",
            type=Path,
            default=DEFAULT_ORDERS,
            help="Upstream order Parquet file (default: shipped one-frame order)",
        )
    execution.add_argument("--query", required=True, help="query ID or all")
    execution.add_argument(
        "--explain",
        action="store_true",
        help="Print the first 20 execution steps per method",
    )
    args = parser.parse_args(argv)
    if args.command == "extract-frames":
        extract_frames(args.data_root, args.videos)
        return
    data = V3C1Data(args.data_root, orders_path=args.orders.resolve(), live=args.live)
    models = (
        LiveModels.open(data.root / "frames", args.device, args.api_base)
        if args.live
        else nullcontext()
    )
    if args.command == "calibrate":
        with models as live:
            calibrate(data, live=live)
        return

    queries = (
        list(data.queries.evaluation)
        if args.query == "all"
        else [data.queries.input_ids.get(args.query, args.query)]
    )
    if not queries:
        execution.error("query registry has no evaluation queries")
    if args.live and any(not data.query_text(query) for query in queries):
        execution.error("live execution requires query text in queries.json")
    parameters = load_parameters(data)

    with models as live:
        summary = []
        for index, query in enumerate(queries, 1):
            print(f"[{index}/{len(queries)}] {query}", flush=True)
            result = run(data, query, args.explain, live, parameters=parameters)
            summary.extend(
                {key: value for key, value in row.items() if key != "trace"}
                for row in result["results"]
            )
        if args.query == "all":
            print_summary(summary, queries)
            folder = "live_results" if live else "results"
            write_json(
                data.root / folder / f"all_k{data.config['k']}.json",
                {"format": "bunny-v3c1-summary-v1", "results": summary},
            )


if __name__ == "__main__":
    main()
