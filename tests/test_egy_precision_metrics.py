from __future__ import annotations

from typing import Any

import pytest

from qwen_hotword.evaluation import egy_precision_metrics as metrics
from qwen_hotword.evaluation.egy_corpus_hotwords import phrase_present


def _steps(*steps: list[str]) -> list[list[dict[str, Any]]]:
    return [[{"word": word} for word in words] for words in steps]


def test_full_reference_nested_targets_and_fixed_denominators(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    table = [
        {"id": key, "surface": word}
        for key, word in [("a", "بنك مصر"), ("b", "مصر"), ("c", "روما"), ("d", "دبي")]
    ]
    rows: list[dict[str, Any]] = [
        {
            "source_group": "keywords",
            "id": "one",
            "text": "بَنْك مِصْر، روما",
            "expected_ids": ["a", "c"],
            "assignment": {"sheet": "单词", "surface": "روما", "active": False},
        },
        {
            "source_group": "keywords",
            "id": "two",
            "text": "هنا",
            "expected_ids": [],
            "assignment": None,
        },
    ]
    key = "egy_keywords@@ar"
    baseline = {key: {"one": _steps(["بنك مصر", "مصر"], ["مصر"]), "two": _steps(["دبي"])}}
    filtered = {key: {"one": _steps(["بنك مصر"], []), "two": _steps([])}}
    variants = {
        "baseline": baseline,
        "score_080": baseline,
        "score_085": filtered,
        "precision": filtered,
    }
    calls: list[str] = []

    def counted(text: str, word: str) -> bool:
        calls.append(word)
        return phrase_present(text, word)

    monkeypatch.setattr(metrics, "phrase_present", counted)
    report = metrics.score_variants(rows, table, variants, {})
    assert sorted(calls) == sorted(["بنك مصر", "مصر", "دبي"])
    assert report["baseline"] == report["score_080"]
    assert report["precision"] == report["score_085"]
    for variant in report.values():
        for score in variant["by_source"]["keywords"].values():
            assert score["sample_count"] == 2
            assert score["expected_target_sample_pairs"] == 2
            assert score["assigned_samples"] == 1
            assert score["assigned_hits"] == score["assigned_recall"] == 0
        assert set(variant["by_sheet"]["keywords"]) == {"单词"}
        assert variant["by_sheet"]["keywords"]["单词"]["last_context"]["sample_count"] == 1
    before = report["baseline"]["by_source"]["keywords"]
    assert before["last_context"]["target_hits"] == 0
    assert before["last_context"]["in_ref_rate"] == 0.5
    ever = before["ever_delivered"]
    assert ever["selected_word_sample_pairs"] == 3
    assert ever["words_absent_from_full_reference"] == 1
    assert ever["in_ref_rate"] == 2 / 3
    assert ever["mean_candidates"] == 1.5
    assert ever["target_hits"] == 1 and ever["target_recall"] == 0.5
    after = report["precision"]["by_source"]["keywords"]
    assert after["last_context"]["in_ref_rate"] is None
    assert after["last_context"]["empty_samples"] == 2
    assert after["ever_delivered"]["nonempty_rate"] == 0.5
    assert after["ever_delivered"]["in_ref_rate"] == 1


def test_twin_counts_are_recording_scoped_and_never_substitute_for_target() -> None:
    table = [{"id": "p", "surface": "قلم"}, {"id": "a", "surface": "ألم"}]
    rows = [
        {
            "source_group": "homophones",
            "id": uid,
            "text": "قلم",
            "expected_ids": ["p"],
            "assignment": {"sheet": sheet, "surface": "قلم"},
        }
        for uid, sheet in [("one", "埃及方言"), ("two", "现代标准语")]
    ]
    key = "egy_homophones@@ar"
    contexts = {key: {"one": _steps(["قلم"], ["ألم"]), "two": _steps(["قلم", "ألم"])}}
    variants = {
        "baseline": contexts,
        "precision": {key: {"one": _steps([], []), "two": _steps(["قلم"])}},
    }
    report = metrics.score_variants(rows, table, variants, {"قلم": {"ألم"}})
    before = report["baseline"]["by_source"]["homophones"]
    last = before["last_context"]
    assert last["assigned_hits"] == last["target_hits"] == 1
    assert last["target_and_twin_samples"] == last["twin_only_samples"] == 1
    assert before["ever_delivered"]["target_and_twin_samples"] == 2
    first = report["baseline"]["by_sheet"]["homophones"]["埃及方言"]
    assert first["last_context"]["assigned_recall"] == 0
    assert first["ever_delivered"]["assigned_recall"] == 1
    after = report["precision"]["by_source"]["homophones"]["last_context"]
    assert after["assigned_recall"] == 0.5
    assert after["target_and_twin_samples"] == after["twin_only_samples"] == 0


def test_no_assignment_or_txt_target_and_unseen_candidate() -> None:
    row: dict[str, Any] = {
        "id": "1",
        "source_group": "keywords",
        "text": "هنا",
        "expected_ids": [],
        "assignment": None,
    }
    key = "egy_keywords@@ar"
    variants = {"baseline": {key: {"1": _steps([])}}}
    report = metrics.score_variants([row], [], variants, {})["baseline"]
    assert report["by_sheet"] == {"keywords": {}}
    last = report["by_source"]["keywords"]["last_context"]
    assert last["assigned_recall"] is last["target_recall"] is last["in_ref_rate"] is None
    variants["precision"] = {key: {"1": _steps(["دبي"])}}
    with pytest.raises(ValueError, match="outside baseline"):
        metrics.score_variants([row], [], variants, {})


def test_twins_use_assigned_sheet_and_pair_even_when_words_overlap() -> None:
    def source(sheet: str, code: str, pair: str = "") -> dict[str, str]:
        return {"group": "homophones", "sheet": sheet, "code": code, "pair": pair}

    eg = source("埃及", "EG01A", "1")
    ms = source("标准", "MS01A", "1")
    second = source("埃及", "EG02A")
    table = [
        {"id": "p", "surface": "قلم", "sources": [eg, ms, second]},
        {"id": "a", "surface": "ألم", "sources": [source("埃及", "EG01B", "1")]},
        {"id": "b", "surface": "علم", "sources": [source("标准", "MS01B", "1")]},
        {"id": "c", "surface": "حلم", "sources": [source("埃及", "EG02B")]},
    ]
    rows: list[dict[str, Any]] = [
        {
            "id": uid,
            "source_group": group,
            "text": "قلم",
            "expected_ids": ["p"],
            "assignment": {"surface": "قلم", **assignment},
        }
        for uid, group, assignment in [
            ("1", "homophones", eg),
            ("2", "homophones", ms),
            ("3", "homophones", second),
            ("4", "keywords", {"sheet": "单词"}),
        ]
    ]
    baseline = {
        "egy_homophones@@ar": {
            "1": _steps(["قلم", "علم", "حلم"]),
            "2": _steps(["علم"]),
            "3": _steps(["قلم", "حلم"]),
        },
        "egy_keywords@@ar": {"4": _steps(["ألم"])},
    }
    twins = {"قلم": {"ألم", "علم", "حلم"}}
    report = metrics.score_variants(rows, table, {"baseline": baseline}, twins)["baseline"]
    egypt = report["by_sheet"]["homophones"]["埃及"]["last_context"]
    assert egypt["target_and_twin_samples"] == 1
    assert report["by_sheet"]["homophones"]["标准"]["last_context"]["twin_only_samples"] == 1
    assert report["by_source"]["keywords"]["last_context"]["twin_only_samples"] == 0
