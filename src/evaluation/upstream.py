"""Load upstream video orders for warm-up and evaluation."""

from collections.abc import Collection, Mapping
from pathlib import Path

import pyarrow.parquet as pq


def load_orders(
    path: Path, video_ids: Collection[str] | None, *, allow_subset: bool = False
) -> dict[str, list[str]]:
    ranks: dict[str, list[tuple[int, str]]] = {}
    columns = ["query", "rank", "video_id"]
    with pq.ParquetFile(path) as source:
        if not set(columns) <= set(source.schema_arrow.names):
            raise ValueError(f"{path}: expected query, rank, and video_id columns")
        for batch in source.iter_batches(columns=columns):
            for row in batch.to_pylist():
                ranks.setdefault(row["query"], []).append(
                    (row["rank"], row["video_id"])
                )

    if not ranks:
        raise ValueError(f"no upstream orders in {path}")
    expected = set(video_ids) if video_ids is not None else None
    orders = {}
    for query, order in ranks.items():
        order.sort()
        if any(rank != index for index, (rank, _) in enumerate(order, 1)):
            raise ValueError(
                f"{path}: ranks for {query or 'the default'} must be consecutive from 1"
            )
        videos = [video for _, video in order]
        selected = set(videos)
        if len(videos) != len(selected) or (
            expected is not None and not selected <= expected
        ):
            raise ValueError(
                f"{path}: order for {query or 'the default'} must use unique known video IDs"
            )
        if expected is not None and not allow_subset and selected != expected:
            raise ValueError(
                f"{path}: order for {query or 'the default'} must contain each video ID exactly once"
            )
        orders[query] = videos
    return orders


def order_for_query(orders: Mapping[str, list[str]], query: str) -> list[str]:
    """Use the explicit order when present, otherwise the blank-query default."""
    order = orders.get(query, orders.get(""))
    if order is None:
        raise ValueError(f"missing upstream order for {query}")
    return order
