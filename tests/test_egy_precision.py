from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import pytest

from qwen_hotword.evaluation.egy_corpus_hotwords import expected_ids
from qwen_hotword.evaluation.egy_excel_targets import assigned_recall
from qwen_hotword.evaluation.egy_precision import MODE, Record, build_variants, excel_twins
from qwen_hotword.evaluation.external_egy import GROUPS, diagnostics
from qwen_hotword.phonemes.mfa_v03_assets import sha, write_json
from scripts import export_egy_precision as runner
from scripts.evaluate_egy_corpus_hotwords import read
from scripts.evaluate_egy_excel import CONFIG
from scripts.export_egy_stream_delivery import build_delivery, publish

# Synthetic phones deliberately span both exact and non-exact Excel pairs.
PHONES = {
    "قلم": "q a l a m",
    "ألم": "ʔ a l a m",
    "قدم": "q a d a m",
    "هنا": "h e n a",
    "هناا": "h e n a",
    "مصر": "m a s r",
    "سلام": "s a l a m",
}
KEY = "egy_homophones@@ar"


def terms() -> list[Record]:
    codes = {"قلم": ["EG01A", "MS01A"], "ألم": ["EG01B"], "قدم": ["MS01B"]}
    return [
        {
            "id": word,
            "surface": word,
            "sources": [
                {"sheet": code[:2], "pair": code[:-1], "code": code, "group": "homophones"}
                for code in codes.get(word, [])
            ],
            "pronunciation": {"status": "active", "label": {"phones": phones.split()}},
        }
        for word, phones in PHONES.items()
    ]


def c(word: str, score: float) -> Record:
    return {"word": word, "phoneme": PHONES[word], "score": score}


def test_causal_rival_lock_ties_cutoffs_and_cap() -> None:
    table = terms()
    twins = excel_twins(table)
    assert twins["قلم"] == {"ألم", "قدم"}
    assert twins["قدم"] == {"قلم"}
    first = [c("ألم", 0.99), c("قلم", 0.98), c("قدم", 0.97), c("هنا", 0.90), c("سلام", 0.85)]
    second = [c("قلم", 1), c("هناا", 0.99), c("سلام", 0.85), c("مصر", 0.80)]
    tie = [c("قلم", 0.95), c("ألم", 0.95), c("هنا", 0.90), c("هناا", 0.90)]
    streams = {KEY: {"a": [first, second, []], "b": [tie, [c("قلم", 0.90)]], "d": [first]}}
    variants, audit = build_variants(streams, table, twins)
    final = variants["precision"][KEY]
    assert final["a"] == [[first[0], first[2], first[3]], [second[2]], []]
    assert final["d"] == final["a"][:1]
    assert final["b"] == [[], [c("قلم", 0.90)]]
    assert variants["score_080"][KEY]["a"][1] == second
    assert variants["score_085"][KEY]["a"][1] == second[:3]
    assert audit["boundaries"] == 6 and audit["tied_items_abstained"] == 4
    assert audit["empty_boundaries"] == 2 and audit["max_candidates_per_step"] == 3
    assert audit["baseline_conflict_utterances"] == 3 and audit["blocked_by_prior_steps"] == 2
    assert audit["conflict_utterances"] == 0


def test_reject_broken_pairs_and_changed_phones() -> None:
    with pytest.raises(ValueError, match="incomplete"):
        excel_twins(terms()[:2])
    table = terms()
    wrong = dict(c("قلم", 0.9), phoneme="other")
    with pytest.raises(ValueError, match="pronunciation"):
        build_variants({KEY: {"a": [[wrong]]}}, table, excel_twins(table))


def original(source: Path) -> Record:
    cfg: Record = read(CONFIG)
    expected = read(runner.ROOT / "configs/egy_hotword_review.workzone.json")["expected"]
    common = {"effect": "same-step", "chunk_seconds": 2, "qwen_decoder_used": False}
    write_json(
        source / "contract.json", {**common, "config": cfg, "source": {"expected": expected}}
    )
    table = terms()
    rows: list[Record] = []
    for group, word in zip(GROUPS, ("قلم", "مصر"), strict=True):
        rows.append(
            {
                "source_group": group,
                "id": group,
                "audio_path": group + ".wav",
                "audio_sha256": "a" * 64,
                "duration_seconds": 2.5,
                "language": "ar",
                "txt_path": group + ".txt",
                "text": word,
                "expected_ids": sorted(expected_ids(word, table)),
                "assignment": {"surface": word, "sheet": "EG", "pair": "EG01"},
                "assignment_method": "sentence",
            }
        )
    write_json(source / "table.json", table)
    write_json(source / "inputs.json", rows)

    def predict(_: Record) -> list[Record]:
        # Neither of the last two words may be promoted, despite clearing the floor.
        ranked = ["ألم", "قلم", "قدم", "هنا", "هناا", "مصر", "سلام"]
        return [
            {"end_sample": 32000, "selected_matches": []},
            {
                "end_sample": 40000,
                "selected_matches": [
                    {"surface": w, "hotword_id": w, "score": s}
                    for w, s in zip(ranked, [0.99, 0.98, 0.97, 0.95, 0.95, 0.94, 0.91], strict=True)
                ],
            },
        ]

    files, scores = build_delivery(rows, table, predict, groups=GROUPS)
    details, _ = diagnostics(rows, table, files["stream_contexts.json"])
    report = {
        "status": "needs_review",
        **common,
        **expected,
        **scores,
        "coverage": {},
        "assigned": assigned_recall(rows, details),
        "contract_sha256": sha(source / "contract.json"),
        "inputs_sha256": sha(source / "inputs.json"),
        "table_sha256": sha(source / "table.json"),
        "delivery_zip_sha256": sha(publish(source, files)),
    }
    write_json(source / "report.json", report)
    return cfg


def test_export_same_audio_single_mode_no_gold_leak_and_idempotent(tmp_path: Path) -> None:
    source, out = tmp_path / "old", tmp_path / "new"
    cfg = original(source)
    before = sha(source / "delivery.zip")
    result = runner.export(source, out, cfg)
    runner.print_results(result)
    assert result["status"] == "needs_review"
    assert result["audit"]["boundaries"] == 4
    assert result == runner.export(source, out, cfg) == read(out / "report.json")
    assert before == sha(source / "delivery.zip")
    with ZipFile(source / "delivery.zip") as old, ZipFile(out / "delivery.zip") as new:
        assert old.namelist() == new.namelist()
        for name in ("delivery/audio_manifest.json", "delivery/durations.json"):
            assert new.read(name) == old.read(name)
        streams = json.loads(new.read("delivery/stream_contexts.json"))
        assert list(streams) == [MODE]
        for group in GROUPS:
            # Same retrieval, different reference and assignment. Same output, no rank 6/7.
            assert streams[MODE][f"egy_{group}@@ar"][group] == [
                [],
                [c("ألم", 0.99), c("قدم", 0.97)],
            ]
    last = result["variants"]["precision"]["by_source"]["homophones"]["last_context"]
    assert last["twin_only_samples"] == 1 and last["assigned_hits"] == 0
    subprocess.run(
        [
            sys.executable,
            "-B",
            str(runner.ROOT / "tests/fixtures/stream_interface_v1_validator.py.txt"),
            "--ctx",
            str(out / "delivery/stream_contexts.json"),
            "--durations",
            str(out / "delivery/durations.json"),
        ],
        check=True,
    )
    write_json(source / "inputs.json", [])
    with pytest.raises(ValueError, match="pinned input"):
        runner.export(source, out, cfg)


def test_changed_baseline_rejected_before_publication(tmp_path: Path) -> None:
    source, out = tmp_path / "old", tmp_path / "new"
    cfg = original(source)
    report = read(source / "report.json")
    report["by_source"]["keywords"][MODE]["ever_delivered"]["target_hits"] += 1
    write_json(source / "report.json", report)
    with pytest.raises(ValueError, match="复算"):
        runner.export(source, out, cfg)
    assert not (out / "delivery.zip").exists()
