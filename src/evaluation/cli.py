"""Shared command-line options and reporting. No inference happens here."""

import argparse
from pathlib import Path

from bunny.core import Policy


def add_qwen_options(parser: argparse.ArgumentParser, *, device: str) -> None:
    parser.add_argument(
        "--time", action="store_true", help="Time scoring and Qwen on reached frames"
    )
    parser.add_argument(
        "--frames", type=Path, help="Root of materialized JPEGs for --time"
    )
    parser.add_argument("--api-base", help="Qwen endpoint for --time, including /v1")
    parser.add_argument(
        "--device",
        default=device,
        help=f"Scoring device for --time (default: {device})",
    )


def print_results(rows: list[dict], *, explain: bool = False) -> None:
    for row in rows:
        clip = "clip_frames" in row
        frames = row["clip_frames" if clip else "detector_frames"]
        scorer = "CLIP" if clip else "YOLO"
        print(
            f"{row['method']}: {row['results']}/{row['k']} results, "
            f"{frames} {scorer} frames, {row['verifier_calls']} verifier calls, "
            f"cost {row['cost']:.2f}",
            flush=True,
        )
        if "qwen_seconds" in row:
            seconds = row["clip_seconds" if clip else "yolo_seconds"]
            timing = (
                f"  {scorer} {seconds:.2f}s + Qwen {row['qwen_seconds']:.2f}s = "
                f"{row['model_seconds']:.2f}s"
            )
            if "qwen_cached_agreements" in row:
                timing += f"; {row['qwen_cached_agreements']}/{row['verifier_calls']} judgments agree"
            print(timing, flush=True)
        if explain:
            trace = row["trace"]
            for step in trace[:20]:
                print(
                    f"  {step['step']:>3} {step['action']:<7} {step['stage']:<10} "
                    f"{step['videos'][:5]}{'...' if len(step['videos']) > 5 else ''} "
                    f"{'accepted' if step['accepted'] else ''}"
                )
            if len(trace) > 20:
                print(f"  ... {len(trace) - 20} more steps in the saved result")


def summarize(rows: list[dict], query_ids: list[str]) -> list[dict]:
    """Compare mean query costs, not the mean of per-query ratios."""
    if not query_ids or len(set(query_ids)) != len(query_ids):
        raise ValueError("expected distinct query IDs")
    frames = "clip_frames" if rows and "clip_frames" in rows[0] else "detector_frames"
    metrics = [frames, "verifier_calls", "cost"]
    if rows and "qwen_seconds" in rows[0]:
        metrics.extend(
            [
                "clip_seconds" if frames == "clip_frames" else "yolo_seconds",
                "qwen_seconds",
                "model_seconds",
            ]
        )
    if rows and "clip_model_seconds" in rows[0]:
        metrics.extend(["clip_model_seconds", "simulated_verifier_seconds"])

    summary = []
    for policy in Policy:
        matched = [row for row in rows if row["method"] == policy.value]
        if len(matched) != len(query_ids) or {r["query"] for r in matched} != set(
            query_ids
        ):
            raise ValueError(f"incomplete results for {policy.value}")
        means = {key: sum(r[key] for r in matched) / len(matched) for key in metrics}
        summary.append(
            {
                "method": policy.value,
                "reached_k": sum(r["reached_k"] for r in matched),
                **means,
            }
        )
    baseline = summary[0]["cost"]
    if baseline <= 0:
        raise ValueError("Ordered Scan must have positive modeled cost")
    for row in summary:
        row["relative_cost"] = row["cost"] / baseline
    return summary


def print_summary(rows: list[dict], query_ids: list[str]) -> None:
    summary = summarize(rows, query_ids)
    if "clip_model_seconds" in summary[0]:
        print("Mean seconds per query (image loading excluded from model time):")
        print("method          CLIP measured  verifier simulated  model total")
        for row in summary:
            clip = row["clip_model_seconds"]
            verifier = row["simulated_verifier_seconds"]
            print(
                f"{row['method']:<13} {clip:>15.2f} {verifier:>19.2f} {clip + verifier:>12.2f}"
            )
    frames = "clip_frames" if "clip_frames" in summary[0] else "detector_frames"
    scorer = "CLIP" if frames == "clip_frames" else "YOLO"
    if "qwen_seconds" in summary[0]:
        print("Mean measured seconds per query:")
        print(f"method          {scorer}      Qwen     total")
        for row in summary:
            scoring = row["clip_seconds" if scorer == "CLIP" else "yolo_seconds"]
            verification = row["qwen_seconds"]
            total = row["model_seconds"]
            print(
                f"{row['method']:<13} {scoring:>7.2f} {verification:>9.2f} {total:>9.2f}"
            )
    count = len(query_ids)
    print(
        f"Mean modeled cost across {count} {'query' if count == 1 else 'queries'} ({scorer}-frame equivalents):"
    )
    print(f"method         cost  /ordered  {scorer} frames  verifier calls  reached K")
    for row in summary:
        print(
            f"{row['method']:<13} {row['cost']:>6.1f}  {row['relative_cost']:>8.2f}"
            f"  {row[frames]:>11.1f}  {row['verifier_calls']:>14.1f}"
            f"  {row['reached_k']:>4}/{count}"
        )
