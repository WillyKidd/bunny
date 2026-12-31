"""Run YouTube-8M object queries from a supplied upstream order."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path

from ..cli import add_qwen_options, print_results, print_summary
from ..queries import QueryRegistry
from ..runner import write_json
from .calibration import Calibration, calibrate
from .data import DATA, YouTube8MData
from .experiment import compare_query
from .timing import Timing


def run(
    data: YouTube8MData,
    query_id: str,
    target: str,
    calibration: Calibration,
    timing: Timing | None = None,
) -> dict:
    query = data.query(target, query_id=query_id)
    k = data.config["k"]
    rows = compare_query(data, query_id, query, calibration, timing)
    print_results(rows)
    output = {
        "query": query_id,
        "order": data.order_name,
        "k": k,
        "results": rows,
    }
    folder = data.root / ("timings" if timing else "results")
    write_json(folder / data.order_name / f"{query_id}_k{k}.json", output)
    return output


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument(
        "--orders",
        type=Path,
        default=DATA / "upstream_order" / "paine.parquet",
        help="Evaluation order Parquet file (default: shipped PAINE order)",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--query", help="Query ID or all")
    mode.add_argument(
        "--calibrate",
        action="store_true",
        help=(
            "Fit models from cached detections and judgments using "
            "upstream_order/warmup.parquet under data-root"
        ),
    )
    add_qwen_options(parser, device="cuda:0")
    parser.add_argument(
        "--weights",
        type=Path,
        default=Path("yolo11s.pt"),
        help="YOLO weights for --time (default: yolo11s.pt)",
    )
    args = parser.parse_args(argv)
    if args.calibrate:
        if args.time:
            parser.error("--time is only available with --query")
        output = calibrate(args.data_root)
        print(f"Saved {output}", flush=True)
        return
    if args.time and not (args.frames and args.api_base):
        parser.error("--time requires --frames and --api-base")
    registry_path = args.data_root / "queries.json"
    if not registry_path.exists():
        registry_path = DATA / "queries.json"
    registry = QueryRegistry.load(registry_path)
    data = YouTube8MData(args.data_root, args.orders)
    calibration = Calibration.load(data)
    queries = (
        list(registry.evaluation)
        if args.query == "all"
        else [registry.input_ids.get(args.query, args.query)]
    )
    if not queries:
        parser.error("query registry has no evaluation queries")
    targets = {q: registry.evaluation.get(q, {}).get("target", q) for q in queries}
    if "" not in data.orders and (missing := sorted(set(queries) - data.orders.keys())):
        parser.error("Missing upstream orders for: " + ", ".join(missing))
    models = nullcontext()
    if args.time:
        models = Timing.open(args.frames, args.weights, args.device, args.api_base)
    with models as timing:
        results = []
        for index, (query_id, target) in enumerate(targets.items(), 1):
            print(f"[{index}/{len(targets)}] {query_id}: {target}", flush=True)
            output = run(data, query_id, target, calibration, timing)
            results.extend(output["results"])
        if args.query == "all":
            print_summary(results, queries)


if __name__ == "__main__":
    main()
