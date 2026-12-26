from __future__ import annotations

import json
import wave
import zipfile
from pathlib import Path
from typing import Any

import pytest

from qwen_hotword.evaluation.external_egy import GROUPS, pair_files, read_reference, scan
from scripts import evaluate_egy_external as runner


def write_wav(path: Path, *, rate: int = 16000, seconds: int = 1) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(rate)
        stream.writeframes(b"\x00\x00" * rate * seconds)


def test_pairing_repeated_names_and_separate_trees(tmp_path: Path) -> None:
    for name in ("a/01.WAV", "b/01.wav", "wav/02.wav", "c/03.wav", "d/03.wav"):
        write_wav(tmp_path / name)
    for name in ("a/01.txt", "b/01.TXT", "txt/02.txt", "txt/03.txt"):
        p = tmp_path / name
        p.parent.mkdir(exist_ok=True)
        p.write_text("بنك مصر", encoding="utf-8-sig")
    pairs, problems = pair_files(tmp_path)
    assert len(problems) == 3  # Reject the two ambiguous WAVs and the single TXT.
    assert [(w.parent.name, t.parent.name) for w, t in pairs] == [
        ("a", "a"),
        ("b", "b"),
        ("wav", "txt"),
    ]
    assert all(read_reference(t) == "بنك مصر" for _, t in pairs)


def table() -> list[dict[str, Any]]:
    entries = [
        {
            "id": str(i),
            "surface": w,
            "role": "distractor",
            "pronunciation": {"status": "active", "label": {"phones": ["a", "b"]}},
        }
        for i, w in enumerate(["عمان", "باريس", "النيل", "مصر", "لندن", "بنك مصر", "دبي"])
    ]
    entries.append({"id": "x", "surface": "روما", "pronunciation": {"status": "inactive"}})
    return entries


def test_reference_scoring_and_invalid_files(tmp_path: Path) -> None:
    pytest.importorskip("soundfile")
    for name, text in [("good", "بَنْك مِصْر، بنك مصر روما"), ("bad", "")]:
        write_wav(tmp_path / (name + ".wav"))
        (tmp_path / (name + ".txt")).write_text(text, encoding="utf-16")
    rows, audit = scan("keywords", tmp_path, table())
    assert rows[0]["expected_ids"] == ["5", "x"]
    assert audit["target_pairs"] == 2 and audit["inactive_target_pairs"] == 1
    assert len(audit["issues"]) == 1


def test_external_wav_streaming_report_and_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    pytest.importorskip("soundfile")
    pytest.importorskip("librosa")
    # Same basename in different datasets, different sample rates, no 2078/580 assumption.
    for group, text, rate, duration in [
        ("homophones", "سلام عليكم", 16000, 1),
        ("keywords", "بنك مصر روما", 8000, 3),
    ]:
        write_wav(tmp_path / group / "001.wav", rate=rate, seconds=duration)
        (tmp_path / group / "001.txt").write_text(text, encoding="utf-8")
    source = {
        "model": "model",
        "head": "head",
        "table": str(tmp_path / "table.json"),
        "table_sha256": "t",
        "expected": {"best_epoch": 29},
        "files": {},
        "code": {},
        "vocab": str(runner.ROOT / "configs/phonemes/en_ar_native_ipa_vocab.v1.1.json"),
    }
    (tmp_path / "table.json").write_text(json.dumps(table()), encoding="utf-8")
    cfg = {"datasets": {group: str(tmp_path / group) for group in GROUPS}}
    out = tmp_path / "out"
    calls: list[int] = []

    def predict(detector: Any, waveform: Any, vocab: Any, *, saved_raw_rank_depth: int) -> Any:
        assert detector == "fake" and len(vocab.tokens) == 167
        assert saved_raw_rank_depth == 64
        calls.append(len(waveform))
        # The intended word appears at rank six only at the 2s step.
        return {
            "selected_matches": [
                {"hotword_id": t["id"], "surface": t["surface"], "score": 1 - 0.02 * i}
                for i, t in enumerate(table()[: 7 if len(waveform) == 32000 else 1])
            ]
        }

    monkeypatch.setattr(runner, "assets", lambda _: source)
    monkeypatch.setattr(runner, "load_detector", lambda *_: "fake")
    monkeypatch.setattr(runner, "_retrieve_waveform", predict)
    for name in ("CUDA_VISIBLE_DEVICES", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        monkeypatch.setenv(name, "")
    result = runner.run(cfg, out, 4)
    runner.print_metrics(result)
    assert "N/A" in capsys.readouterr().out
    assert calls == [16000, 32000, 48000]
    assert result["status"] == "needs_review"
    assert (
        result["by_source"]["homophones"]["RAG_top5_stream"]["last_context"]["target_recall"]
        is None
    )
    assert (
        result["no_target"]["homophones"]["RAG_top7_stream"]["ever_delivered"]["candidate_rate"]
        == 1
    )
    terms = result["by_source"]["keywords"]
    assert terms["RAG_top5_stream"]["ever_delivered"]["target_hits"] == 0
    assert terms["RAG_top7_stream"]["ever_delivered"]["target_recall"] == 0.5
    assert terms["RAG_top7_stream"]["last_context"]["target_hits"] == 0
    assert len(json.loads((out / "unmatched.json").read_text(encoding="utf-8"))) == 1
    with zipfile.ZipFile(out / "delivery.zip") as archive:
        manifest = json.loads(archive.read("delivery/audio_manifest.json"))
        assert set(manifest) == {"egy_homophones@@ar", "egy_keywords@@ar"}
        assert "text" not in manifest["egy_keywords@@ar"]["keywords/001"]
    monkeypatch.setattr(runner, "load_detector", lambda *_: pytest.fail("reloaded model"))
    resumed = runner.run(cfg, out, 5)
    assert resumed["reused_audio"] == 2 and resumed["computed_audio"] == 0
    assert resumed["delivery_zip_sha256"] == result["delivery_zip_sha256"]
    (tmp_path / "keywords/001.txt").write_text("باريس", encoding="utf-8")
    with pytest.raises(ValueError, match="sealed identity"):
        runner.run(cfg, out, 5)
