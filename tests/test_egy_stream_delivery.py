from __future__ import annotations

import copy
import json
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any

import pytest

from scripts import export_egy_stream_delivery as delivery


def inputs() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    table = [
        {
            "id": f"h{i}",
            "surface": word,
            "pronunciation": {"status": "active", "label": {"phones": ["b", "a"]}},
        }
        for i, word in enumerate(["القاهرة", "مصر", "باريس", "لندن", "عمان", "دبي", "بغداد"])
    ]
    table.append({"id": "inactive", "surface": "روما", "pronunciation": {"status": "inactive"}})
    rows = [
        {
            "id": "audio-1",
            "source_group": "open_source",
            "language": "ar",
            "duration_seconds": 4.5,
            "audio_path": "/audio.wav",
            "audio_sha256": "sha",
            "text": "القاهرة روما",
        }
    ]
    matches = [
        {"hotword_id": t["id"], "surface": t["surface"], "score": 1 - i * 0.03}
        for i, t in enumerate(table[:7])
    ]
    prefixes = [
        {"end_sample": 32000, "selected_matches": matches},
        {"end_sample": 64000, "selected_matches": []},
        {"end_sample": 72000, "selected_matches": []},
    ]
    return rows, table, prefixes


def test_causal_topk_empty_tail_metrics_and_no_gold_in_delivery(tmp_path: Path) -> None:
    rows, table, prefixes = inputs()
    files, metrics = delivery.build_delivery(rows, table, lambda _: prefixes)
    ctx = files["stream_contexts.json"]
    five = ctx["RAG_top5_stream"]["egy_open_source@@ar"]["audio-1"]
    seven = ctx["RAG_top7_stream"]["egy_open_source@@ar"]["audio-1"]
    assert five[0] == seven[0][:5]
    assert len(seven[0]) == 7
    assert five[1:] == [[], []]  # No shifting or carrying earlier candidates to later steps.
    assert metrics["prefix_count"] == 3
    assert metrics["all"]["RAG_top5_stream"]["last_context"]["target_hits"] == 0
    ever = metrics["all"]["RAG_top7_stream"]["ever_delivered"]
    assert ever["expected_target_sample_pairs"] == 2  # Inactive gold stays in denominator.
    assert ever["target_hits"] == 1
    assert ever["target_recall"] == 0.5
    assert ever["words_absent_from_full_reference"] == 6
    manifest = files["audio_manifest.json"]["egy_open_source@@ar"]["audio-1"]
    assert "text" not in manifest and "expected_ids" not in manifest
    archive = delivery.publish(tmp_path, files)
    before = archive.read_bytes()
    assert delivery.publish(tmp_path, files).read_bytes() == before
    with zipfile.ZipFile(archive) as z:
        assert set(z.namelist()) == {"delivery/" + name for name in files}
        assert z.testzip() is None
    subprocess.run(
        [
            sys.executable,
            "tests/fixtures/stream_interface_v1_validator.py.txt",
            "--ctx",
            str(tmp_path / "delivery/stream_contexts.json"),
            "--durations",
            str(tmp_path / "delivery/durations.json"),
        ],
        check=True,
        capture_output=True,
    )
    changed = copy.deepcopy(files)
    changed["durations.json"]["egy_open_source@@ar"]["audio-1"] = 5
    with pytest.raises(ValueError, match="changed pinned"):
        delivery.publish(tmp_path, changed)
    assert archive.read_bytes() == before


@pytest.mark.parametrize(
    "change",
    [
        "missing",
        "future",
        "tail",
        "duplicate",
        "inactive",
        "wrong_surface",
        "nan_score",
        "unsorted",
    ],
)
def test_reject_corrupt_or_noncausal_cache(change: str) -> None:
    rows, table, prefixes = inputs()
    if change == "missing":
        prefixes.pop(1)
    elif change == "future":
        prefixes[0]["end_sample"] = 64000
    elif change == "tail":
        prefixes[-1]["end_sample"] = 73000
    elif change == "duplicate":
        rows.append(copy.deepcopy(rows[0]))
    elif change == "inactive":
        prefixes[0]["selected_matches"][0]["hotword_id"] = "inactive"
    elif change == "wrong_surface":
        prefixes[0]["selected_matches"][0]["surface"] = "other"
    elif change == "nan_score":
        prefixes[0]["selected_matches"][0]["score"] = float("nan")
    elif change == "unsorted":
        prefixes[0]["selected_matches"].reverse()
    with pytest.raises(ValueError):
        delivery.build_delivery(rows, table, lambda _: prefixes)


@pytest.mark.parametrize("duration,end", [(1, 16000), (2, 32000), (4, 64000)])
def test_exact_and_short_boundaries(duration: int, end: int) -> None:
    rows, table, _ = inputs()
    rows[0]["duration_seconds"] = duration
    prefixes = [{"end_sample": e, "selected_matches": []} for e in delivery.boundaries(end, 16000)]
    _, report = delivery.build_delivery(rows, table, lambda _: prefixes)
    assert report["prefix_count"] == (duration + 1) // 2


@pytest.mark.parametrize("export_only", [False, True])
def test_runner_reuses_cells_without_decoder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, export_only: bool
) -> None:
    rows, table, prefixes = inputs()
    root, source = tmp_path / "root", tmp_path / "run"
    root.mkdir()
    source.mkdir()
    monkeypatch.setattr(delivery, "ROOT", root)
    corpus = root / "corpus"
    corpus.mkdir()
    delivery.write_json(corpus / "table.json", table)
    delivery.write_json(corpus / "selected_audio.json", rows)
    wav = root / "audio.wav"
    wav.write_bytes(b"fake audio for hash check")
    rows[0]["audio_path"], rows[0]["audio_sha256"] = str(wav), delivery.sha(wav)
    delivery.write_json(corpus / "selected_audio.json", rows)
    cfg = {
        "source_output": "corpus",
        "chunk_seconds": 2,
        "expected_samples": 1,
        "expected_target_pairs": 2,
        "expected_table_sha256": delivery.sha(corpus / "table.json"),
    }
    contract = {
        "config": cfg,
        "expected": {"best_epoch": 29},
        "inputs": {
            str(p): delivery.sha(p) for p in (corpus / "table.json", corpus / "selected_audio.json")
        },
        "selection": {},
        "evaluation_scope": "test",
    }
    delivery.write_json(root / "configs/egy_streaming_e2e.workzone.json", cfg)
    delivery.write_json(
        root / "configs/egy_hotword_review.workzone.json", {"expected": contract["expected"]}
    )
    delivery.write_json(source / "contract.json", contract)
    monkeypatch.setattr(delivery.stream, "selection", lambda *_: (contract, rows, table))
    path = source / "prefixes" / (delivery.stream.order_key(rows[0]["id"]) + ".json")
    delivery.stream.save_cell(
        path, {"identity": delivery.stream.row_identity(source, rows[0]), "prefixes": prefixes}
    )
    calls = []
    monkeypatch.setattr(delivery.stream, "prefix_worker", lambda *args: calls.append(args))
    monkeypatch.setattr(delivery.stream, "asr_worker", lambda *_: pytest.fail("decoder invoked"))
    (source / "report.json").write_text('{"status":"needs_review"}')
    result = delivery.run(source, 5, export_only)
    assert result["status"] == "completed"
    assert result["qwen_decoder_used"] is False
    assert len(calls) == (0 if export_only else 1)
    assert json.loads((source / "report.json").read_text()) == {"status": "needs_review"}
    assert delivery.os.environ["CUDA_VISIBLE_DEVICES"] == "5"
    path.unlink()
    with pytest.raises(ValueError, match="missing prefix cache"):
        delivery.run(source, 5, True)
