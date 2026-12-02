# ruff: noqa: E402
import random

import pytest

torch = pytest.importorskip("torch")
from qwen_hotword.hotwords.batch_edit import BatchEdit
from qwen_hotword.hotwords.registry import HotwordEntry
from qwen_hotword.hotwords.scoring import (
    DecodedPhoneme,
    HotwordScoringConfig,
    _score_candidate,
)
from qwen_hotword.training.edit_distance import sequence_edit_distance


def entry(uid: int, ids: tuple[int, ...]) -> HotwordEntry:
    w = str(uid)
    return HotwordEntry(w, "zh", w, w, (w,), w, (w,), ids, "fixture", 0)


def test_rag_windows_and_tie_break_are_reference_exact() -> None:
    rng = random.Random(183)
    words = [
        entry(i, tuple(rng.randrange(2, 7) for _ in range(m)))
        for i, m in enumerate((1, 2, 3, 4, 8, 13, 29, 30, 31, 33))
    ]
    batch = BatchEdit(words, 183, "cpu")
    cfg = HotwordScoringConfig(minimum_phonemes=1)
    for n in (0, 1, 2, 6, 17, 48):
        decoded = tuple(
            DecodedPhoneme(rng.randrange(2, 7), rng.choice((0.5, 0.75, 0.99)), i, i + 1)
            for i in range(n)
        )
        hints = {e.hotword_id: rng.choice((None, -9, 0, 2, 7, n + 8)) for e in words}
        expected = {
            e.hotword_id: _score_candidate(
                e, decoded, cfg, start_hint=hints[e.hotword_id], maximum_start_delta=2
            )
            for e in words
        }
        actual = batch.matches(decoded, words, hints, 2, cfg)
        assert {m.hotword_id: m for m in actual} == expected


@pytest.mark.parametrize(
    "device",
    ["cpu"]
    + (["cuda:0"] if torch.cuda.is_available() else [])
    + (["mps"] if torch.backends.mps.is_available() else []),
)
def test_device_distances_across_prefix_widths(device: str) -> None:
    rng = random.Random(9)
    words = [entry(m, tuple(rng.randrange(2, 11) for _ in range(m))) for m in range(1, 31)]
    batch = BatchEdit(words, 183, device)
    query = [rng.randrange(2, 11) for _ in range(48)]
    starts = [i % 7 for i in range(len(words))]
    distances = batch.distances(
        query, list(range(len(words))), starts, [len(e.token_ids) for e in words], 36
    )
    for i, e in enumerate(words):
        for width in range(1, 37):
            assert distances[i, width - 1] == sequence_edit_distance(
                e.token_ids, tuple(query[starts[i] : starts[i] + width])
            )


def test_paired_report_counts_positive_negative_and_prefix_results() -> None:
    from types import SimpleNamespace

    from qwen_hotword.hotwords.anchor_index import PhonemeAnchorIndex
    from qwen_hotword.inference.paired_rag import benchmark

    words = (entry(1, (2, 3)),)
    owners = {"1": words[0]}
    d = SimpleNamespace(
        device="cpu",
        anchor_index=PhonemeAnchorIndex(words),
        hotword_by_id=owners,
        anchor_start_radius=2,
        anchor_shortlist_size=64,
        scoring_config=HotwordScoringConfig(minimum_phonemes=1),
    )
    logits = torch.zeros((3, 5))
    logits[torch.arange(3), [2, 0, 3]] = 8
    length = torch.tensor(3)
    out = benchmark(
        d,
        words,
        owners,
        5,
        [("a", 0, logits, length, {"1"}), ("b", 0, torch.zeros_like(logits), length, set())],
    )
    assert out["precision_equal"] and out["matching_prefixes"] == {5: 2, 7: 2}
    assert out["final_target_pairs"] == 1
    assert out["final_target_hits_reference_batched"] == {5: [1, 1], 7: [1, 1]}


def test_shortlist_cut_records_lost_top7_target_and_original_anchor_rank() -> None:
    from types import SimpleNamespace

    from qwen_hotword.inference.paired_rag import benchmark

    # Six exact matches survive both caps. The seventh is ranked 33rd by this index.
    words = tuple(entry(i, (2, 3) if i <= 6 or i == 33 else (4, 4)) for i in range(1, 34))
    owners = {e.hotword_id: e for e in words}
    limits = []

    def query(ids, *, confidences, maximum_candidates):
        limits.append(maximum_candidates)
        return SimpleNamespace(
            candidates=[
                SimpleNamespace(hotword_id=e.hotword_id, best_offset=0)
                for e in words[:maximum_candidates]
            ]
        )

    d = SimpleNamespace(
        device="cpu",
        anchor_index=SimpleNamespace(query=query),
        hotword_by_id=owners,
        anchor_shortlist_size=64,
        anchor_start_radius=2,
        scoring_config=HotwordScoringConfig(minimum_phonemes=1),
    )
    logits = torch.zeros((3, 5))
    logits[torch.arange(3), [2, 0, 3]] = 8
    report = benchmark(
        d,
        words,
        owners,
        5,
        [("test33", 0, logits, torch.tensor(3), {"33"})],
        repeats=2,
        compare_shortlists=True,
    )
    assert set(limits) == {32, 64} and d.anchor_shortlist_size == 64
    assert report["final_target_hits"][7] == {"top64": 1, "top32": 0}
    assert report["changed_prefixes"][7] == 1
    (diff,) = report["differences"]
    (lost,) = diff["truncated_top7"]
    assert (lost["word"], lost["anchor_rank"]) == ("33", 33)
    assert set(report["metrics"]) == {"top64", "top32"}
