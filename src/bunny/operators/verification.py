"""Cached and OpenAI-compatible Qwen verification operators."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from time import perf_counter

from . import FrameScore, FrameVerifier


def parse_binary_answer(answer: str) -> bool:
    """Use the parser from the timed Qwen experiments."""
    parts = answer.strip().upper().split(maxsplit=1)
    return bool(parts) and parts[0].rstrip(".,:;!") == "YES"


class CachedQwenVerifier:
    """Strict replay: an absent judgment is not a negative judgment."""

    def __init__(self, judgments: Mapping[tuple[str, int], bool]) -> None:
        self.judgments = judgments

    def verify(self, video_id: str, frame_id: int, score: FrameScore) -> bool:
        key = (video_id, frame_id)
        if key not in self.judgments:
            raise ValueError(f"missing verifier judgment: {key}")
        return self.judgments[key]


class LiveQwenVerifier:
    """Qwen call with workload-provided exact prompt and image data URL.

    V3C1 sends its materialized frame; YouTube-8M supplies the marked proposal
    and enlarged crop. Rendering belongs to the workload, not this transport.
    """

    def __init__(
        self,
        client: object,
        model: str,
        request: Callable[[str, int, FrameScore], tuple[str, str]],
    ) -> None:
        self.client = client
        self.model = model
        self.request = request
        self.calls = 0
        self.model_seconds = 0.0

    def verify(self, video_id: str, frame_id: int, score: FrameScore) -> bool:
        prompt, image_url = self.request(video_id, frame_id, score)
        start = perf_counter()
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": image_url}},
                    ],
                }
            ],
            temperature=0.0,
            max_tokens=5,
        )
        self.model_seconds += perf_counter() - start
        self.calls += 1
        answer = str(response.choices[0].message.content or "").strip()
        return parse_binary_answer(answer)


@dataclass
class TimedVerifier:
    """Measure live Qwen calls without changing cached execution decisions."""

    cached: FrameVerifier
    live: LiveQwenVerifier
    agreements: int = 0

    def verify(self, video_id: str, frame_id: int, score: FrameScore) -> bool:
        accepted = self.cached.verify(video_id, frame_id, score)
        self.agreements += self.live.verify(video_id, frame_id, score) == accepted
        return accepted
