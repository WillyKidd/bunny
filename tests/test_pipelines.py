"""Run each dataset's CLI on a small collection with known matches."""

import json
from contextlib import nullcontext
from shutil import copyfile

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

from bunny.operators.verification import LiveQwenVerifier
from evaluation.charades import cli as charades
from evaluation.charades import prepare
from evaluation.v3c1 import cli as v3c1
from evaluation.yt8m import cli as yt8m
from evaluation.yt8m.calibration import WARMUP_TARGETS


def write_orders(path, rows):
    table = pa.Table.from_pylist(
        [
            {"query": query, "rank": rank, "video_id": video}
            for query, rank, video in rows
        ]
    )
    pq.write_table(table, path)


def assert_matches(path, expected):
    rows = json.loads(path.read_text())["results"]
    assert sorted(row["method"] for row in rows) == [
        "bunny",
        "bunny_e",
        "bunny_r",
        "ordered_scan",
    ]
    for row in rows:
        assert row["reached_k"]
        assert sorted(row["video_ids"]) == sorted(expected), row["method"]


def test_charades(tmp_path, monkeypatch):
    # Stand in for CLIP offline: red scores books, green scores food.
    class ColorEncoder:
        model_seconds = 0.0

        def images(self, images):
            self.model_seconds += len(images)
            return np.array([im.getpixel((0, 0))[:2] for im in images]) / 255

        def texts(self, texts):
            return np.array([[1, 0] if "book" in text else [0, 1] for text in texts])

    for module in (prepare, charades):
        monkeypatch.setattr(module, "ClipEncoder", lambda model, device: ColorEncoder())

    # A scores highest for the warm-up query but only B holds a book.
    for video, red in {"a": 240, "b": 180, "c": 60}.items():
        frames = tmp_path / "frames" / f"{video}.mp4"
        frames.mkdir(parents=True)
        for fid in range(0, 540, 60):
            color = (red, 255 if fid == 420 else 0, 0)
            Image.new("RGB", (2, 2), color).save(frames / f"{fid:06d}.png")

    with duckdb.connect(str(tmp_path / "annotations.duckdb")) as db:
        db.execute("""
            CREATE TABLE charades_metadata AS
                SELECT vid, vid AS vname, fid FROM (VALUES ('a'), ('b'), ('c')) v(vid)
                CROSS JOIN range(0, 540, 60) f(fid);
            CREATE TABLE charades_objects (vid VARCHAR, fid INT, oid INT, oname VARCHAR);
            INSERT INTO charades_objects VALUES
                ('b', 0, 1, 'person'), ('b', 0, 2, 'book'),
                ('b', 420, 1, 'person'), ('b', 420, 2, 'food'),
                ('c', 420, 1, 'person'), ('c', 420, 2, 'food'), ('c', 420, 3, 'bag');
            CREATE TABLE charades_relationships AS
                SELECT vid, fid, 1 AS oid1, oid AS oid2, 'holding' AS rname
                FROM charades_objects WHERE oid <> 1;
        """)
    queries = {
        split: [
            {
                "id": id_,
                "text": f"holding {obj}",
                "predicates": [["holding", obj]],
                "cache_key": obj,
            }
        ]
        for split, id_, obj in [("warmup", 1, "book"), ("evaluation", 2, "food")]
    }
    queries["evaluation"].append(
        {"id": 3, "text": "holding a bag", "predicates": [["holding", "bag"]]}
    )
    registry = tmp_path / "queries.json"
    registry.write_text(json.dumps(queries))
    orders = tmp_path / "orders.parquet"
    write_orders(orders, [("", rank, video) for rank, video in enumerate("abc", 1)])

    root = ["--data-root", str(tmp_path)]
    inputs = [*root, "--queries", str(registry), "--orders", str(orders)]
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"warmup_k": 1}))
    charades.main(["calibrate", *inputs, "--live"])
    for query, matches in [("2", ["b", "c"]), ("3", ["c"])]:
        config.write_text(json.dumps({"warmup_k": 1, "k": len(matches)}))
        output = tmp_path / f"live-{query}.json"
        charades.main(
            ["run", *inputs, "--live", "--query", query, "--output", str(output)]
        )
        assert_matches(output, matches)
        for row in json.loads(output.read_text())["results"]:
            assert row["clip_model_seconds"] == row["clip_frames"]
    assert not (tmp_path / "prepared").exists()

    results = tmp_path / "food.json"
    config.write_text(json.dumps({"warmup_k": 1, "k": 2}))
    charades.main(["prepare", *root])
    np.savez(tmp_path / "prepared" / "query_vectors.npz", book=[1, 0], food=[0, 1])
    charades.main(["calibrate", *inputs])
    charades.main(
        [
            "run",
            *inputs,
            "--query",
            "2",
            "--output",
            str(results),
        ]
    )
    assert_matches(results, ["b", "c"])
    for row in json.loads(results.read_text())["results"]:
        assert "clip_model_seconds" not in row


def test_v3c1(tmp_path, monkeypatch):
    config = {
        "format": "bunny-v3c1-v1",
        "k": 2,
        "warmup_k": 2,
        "verifier_cost": 20,
        "initial_batch_charged": False,
        "tau": 4,
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    (tmp_path / "queries.json").write_text(
        json.dumps(
            {
                "warmup": [{"id": 1, "text": "holding a book", "cache_key": "book"}],
                "evaluation": [{"id": 2, "text": "holding food", "cache_key": "food"}],
            }
        )
    )
    videos = ["a", "b", "c", "d"]
    frames = [(video, fid) for video in videos for fid in range(9)]
    (tmp_path / "videos.csv").write_text(
        "video_id,fps,ordering_frame\n" + "".join(f"{v},1,4\n" for v in videos)
    )
    (tmp_path / "frames.csv").write_text(
        "video_id,frame_idx\n" + "".join(f"{v},{f}\n" for v, f in frames)
    )
    # The two embedding dimensions correspond to the two query descriptions.
    peaks = {("a", 2): [0, 0.9], ("b", 4): [0.8, 0], ("d", 8): [0.9, 0.9]}
    vectors = np.array([peaks.get(key, [0.1, 0.1]) for key in frames], dtype=np.float32)
    np.save(tmp_path / "vectors.npy", vectors)
    np.savez(
        tmp_path / "text_vectors.npz",
        book__descriptions=[[1, 0]],
        food__descriptions=[[0, 1]],
    )
    matches = {"book": {("b", 4), ("d", 8)}, "food": {("a", 2), ("d", 8)}}
    with (tmp_path / "judgments.jsonl").open("w") as output:
        for query, accepted in matches.items():
            for video, fid in frames:
                row = {
                    "query": query,
                    "video_id": video,
                    "frame_idx": fid,
                    "accepted": (video, fid) in accepted,
                }
                print(json.dumps(row), file=output)

    orders = tmp_path / "orders.parquet"
    write_orders(
        orders,
        [("", 4, "b"), ("", 2, "c"), ("", 1, "a"), ("", 3, "d")]
        + [("1", rank, video) for rank, video in enumerate("bacd", 1)],
    )
    root = ["--data-root", str(tmp_path), "--orders", str(orders)]
    v3c1.main(["calibrate", *root])
    v3c1.main(["run", *root, "--query", "all"])
    assert_matches(tmp_path / "results/2_k2.json", ["a", "d"])

    class Encoder:
        model_seconds = 0.0

        def images(self, images):
            self.model_seconds += len(images)
            return np.stack(images)

        def texts(self, texts):
            return np.array([[1, 0] if "book" in text else [0, 1] for text in texts])

    class Verifier(LiveQwenVerifier):
        def __init__(self, query):
            self.positive = matches[query.split()[-1]]
            self.calls = 0
            self.model_seconds = 0.0

        def verify(self, video, frame, score):
            self.calls += 1
            self.model_seconds += 2.0
            return (video, frame) in self.positive

    class Models(v3c1.LiveModels):
        def image(self, video, frame):
            return np.asarray(peaks.get((video, frame), [0.1, 0.1]), dtype=np.float32)

        def verifier(self, query_text):
            return Verifier(query_text)

    live = tmp_path / "live"
    live.mkdir()
    for name in ("queries.json", "config.json"):
        copyfile(tmp_path / name, live / name)
    pq.write_table(
        pa.Table.from_pylist(
            [
                {"video_id": video, "fps": 1.0, "frame_indices": list(range(9))}
                for video in videos
            ]
        ),
        live / "videos.parquet",
    )
    monkeypatch.setattr(
        v3c1.LiveModels,
        "open",
        lambda *args: nullcontext(Models(live, Encoder(), None)),
    )
    inputs = ["--data-root", str(live), "--orders", str(orders), "--live"]
    v3c1.main(["calibrate", *inputs])
    v3c1.main(["run", *inputs, "--query", "2"])
    result = live / "live_results/2_k2.json"
    assert_matches(result, ["a", "d"])
    for row in json.loads(result.read_text())["results"]:
        assert row["clip_seconds"] == row["clip_frames"]
        assert row["qwen_seconds"] == row["verifier_calls"] * 2
    assert (live / "live_calibration.reference.npy").is_file()
    assert not (live / "vectors.npy").exists()
    assert not (live / "judgments.jsonl").exists()


def test_yt8m(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"k": 2}))
    frames = " ".join(map(str, range(60)))
    videos = f"video_id,frame_indices\na,{frames}\nb,{frames}\nc,{frames}\nd,{frames}\n"
    (tmp_path / "videos.csv").write_text(videos)
    orders = tmp_path / "orders.parquet"
    write_orders(orders, [("14", rank, video) for rank, video in enumerate("abcd", 1)])
    # Reject the strongest detection. B matches only after further refinement.
    detections, judgments = [], []
    for video, fid, score, accepted in [
        ("a", 0, 0.99, False),
        ("b", 0, 0.90, False),
        ("b", 2, 0.65, True),
        ("c", 0, 0.80, True),
    ]:
        key = {"query": "car", "video_id": video, "frame_idx": fid}
        detections.append(dict(key, confidence=score, x1=0, y1=1, x2=10, y2=11))
        judgments.append(dict(key, accepted=accepted))
    for name, rows in (("detections", detections), ("judgments", judgments)):
        table = pa.Table.from_pylist(
            [
                dict(row, query=target)
                for target in ("car", *WARMUP_TARGETS)
                for row in rows
            ]
        )
        pq.write_table(table, tmp_path / f"{name}.parquet")

    (tmp_path / "queries.json").write_text(
        json.dumps({"evaluation": [{"id": 14, "target": "car"}]})
    )
    warmup = tmp_path / "upstream_order"
    warmup.mkdir()
    write_orders(
        warmup / "warmup.parquet",
        [
            (target, rank, video)
            for target in WARMUP_TARGETS
            for rank, video in enumerate("abc", 1)
        ],
    )
    yt8m.main(["--data-root", str(tmp_path), "--calibrate"])
    fitted = json.loads((tmp_path / "calibration.json").read_text())
    assert fitted["initial_probability"] == 2 / 3

    other_order = orders.with_name("other_order.parquet")
    other_order.write_bytes(orders.read_bytes())
    for path in (orders, other_order):
        yt8m.main(
            ["--data-root", str(tmp_path), "--orders", str(path), "--query", "all"]
        )
    for path in (orders, other_order):
        assert_matches(tmp_path / "results" / path.stem / "14_k2.json", ["b", "c"])
