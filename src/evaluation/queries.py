"""Load query lists without interpreting dataset-specific fields."""

import json
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path


@dataclass(frozen=True)
class QueryRegistry:
    warmup: dict[str, dict]
    evaluation: dict[str, dict]

    @cached_property
    def entries(self) -> dict[str, dict]:
        return self.warmup | self.evaluation

    @cached_property
    def input_ids(self) -> dict[str, str]:
        """Translate keys in existing prepared inputs to public query IDs."""
        return {
            key: query_id
            for query_id, query in self.entries.items()
            if (key := query.get("cache_key") or query.get("target"))
        }

    @classmethod
    def load(cls, path: Path) -> "QueryRegistry":
        splits = json.loads(path.read_text())
        return cls.from_lists(splits.get("warmup", []), splits["evaluation"])

    @classmethod
    def from_lists(cls, warmup: list[dict], evaluation: list[dict]) -> "QueryRegistry":
        warmup_by_id = {str(q["id"]): {**q, "id": str(q["id"])} for q in warmup}
        evaluation_by_id = {str(q["id"]): {**q, "id": str(q["id"])} for q in evaluation}
        if len(warmup_by_id.keys() | evaluation_by_id.keys()) != len(warmup) + len(
            evaluation
        ):
            raise ValueError("query IDs must be unique across warm-up and evaluation")
        return cls(warmup_by_id, evaluation_by_id)
