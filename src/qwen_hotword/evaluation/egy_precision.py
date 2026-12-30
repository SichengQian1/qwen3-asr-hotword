"""Causal, reference-free filtering of the saved Egyptian Excel Top5 candidates."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter, defaultdict
from itertools import groupby
from typing import Any

MODE = "RAG_top5_stream"
MIN_SCORE = 0.85
LIMIT = 3
SCORE_FLOORS = {"score_080": 0.8, "score_085": MIN_SCORE}
POLICY = {
    "mode": MODE,
    "min_score_inclusive": MIN_SCORE,
    "max_per_step": LIMIT,
    "conflicts": ["Excel A/B pair", "identical full IPA sequence (NFC)"],
    "overlapping_ties": "abstain",
    "history": "block rivals of emitted spellings until utterance end, never carry candidates",
    "diagnostic_score_floors": SCORE_FLOORS,
}
Record = dict[str, Any]
Steps = list[list[Record]]
Streams = dict[str, dict[str, Steps]]


def excel_twins(table: list[Record]) -> dict[str, set[str]]:
    """Use all memberships of a spelling, without taking the transitive closure."""
    pairs: dict[tuple[str, str], dict[str, str]] = defaultdict(dict)
    for entry in table:
        for source in entry["sources"]:
            if source["group"] != "homophones":
                continue
            code = source["code"]
            pair = source["pair"] or code[:-1]
            if not re.fullmatch(r"(?:EG|MS)\d{2,3}[AB]", code) or code[:-1] != pair:
                raise ValueError(f"invalid Excel A/B pair: {code} / {pair}")
            members = pairs[source["sheet"], pair]
            if code[-1] in members:
                raise ValueError(f"duplicate Excel pair member: {code}")
            members[code[-1]] = entry["surface"]
    if not pairs:
        raise ValueError("no homophones pairs in Excel table")
    twins: dict[str, set[str]] = defaultdict(set)
    for key, members in pairs.items():
        if set(members) != {"A", "B"} or members["A"] == members["B"]:
            raise ValueError(f"incomplete or collapsed Excel pair: {key}")
        a, b = members["A"], members["B"]
        twins[a].add(b)
        twins[b].add(a)
    return dict(twins)


def _rivals(
    table: list[Record], twins: dict[str, set[str]]
) -> tuple[dict[str, str], dict[str, set[str]]]:
    phones: dict[str, str] = {}
    clusters: dict[str, set[str]] = defaultdict(set)
    for entry in table:
        pronunciation = entry["pronunciation"]
        if pronunciation["status"] == "active":
            word = entry["surface"]
            phones[word] = " ".join(pronunciation["label"]["phones"])
            clusters[unicodedata.normalize("NFC", phones[word])].add(word)
    rivals = {
        word: (cluster - {word}) | twins.get(word, set())
        for cluster in clusters.values()
        for word in cluster
    }
    return phones, rivals


def _utterance(steps: Steps, rivals: dict[str, set[str]], counts: Counter[str]) -> Steps:
    """Input is score-sorted Top5. Resolve equal scores together to avoid order bias."""
    blocked: set[str] = set()
    output: Steps = []
    for step in steps:
        counts["blocked_by_prior_steps"] += sum(c["word"] in blocked for c in step)
        selected: list[Record] = []
        for _, items in groupby(step, key=lambda item: item["score"]):
            available = [item for item in items if item["word"] not in blocked]
            words = {item["word"] for item in available}
            for item in available:
                word = item["word"]
                if not rivals[word].isdisjoint(words):
                    counts["tied_items_abstained"] += 1
                elif len(selected) < LIMIT:
                    selected.append(item)
                    blocked.update(rivals[word])
        output.append(selected)
    return output


def build_variants(
    baseline: Streams, table: list[Record], twins: dict[str, set[str]]
) -> tuple[dict[str, Streams], dict[str, int]]:
    """No assignment, reference text, speaker or future-step scores enter selection."""
    phones, rivals = _rivals(table, twins)
    variants: dict[str, Streams] = {"baseline": baseline}
    for name, floor in SCORE_FLOORS.items():
        variants[name] = {
            key: {
                uid: [[item for item in step if item["score"] >= floor] for step in steps]
                for uid, steps in utterances.items()
            }
            for key, utterances in baseline.items()
        }

    counts: Counter[str] = Counter(tied_items_abstained=0)
    precision: Streams = {}
    for key, utterances in baseline.items():
        precision[key] = {}
        for uid, steps in utterances.items():
            for step in steps:
                if any(phones.get(c["word"]) != c["phoneme"] for c in step):
                    raise ValueError(f"candidate not in frozen active pronunciation table: {uid}")
            filtered = _utterance(variants["score_085"][key][uid], rivals, counts)
            precision[key][uid] = filtered
            # Independent whole-recording check, including rivals in different prefixes.
            for field, timeline in (
                ("baseline_conflict_utterances", steps),
                ("conflict_utterances", filtered),
            ):
                emitted = {c["word"] for step in timeline for c in step}
                counts[field] += int(any(not rivals[w].isdisjoint(emitted) for w in emitted))
            if counts["conflict_utterances"]:
                raise ValueError(f"conflicting spellings in output: {uid}")
            for original, kept in zip(steps, filtered, strict=True):
                if len(kept) > LIMIT or any(
                    c not in original or c["score"] < MIN_SCORE for c in kept
                ):
                    raise ValueError(f"invalid precision boundary: {uid}")
                counts["boundaries"] += 1
                counts["empty_boundaries"] += int(not kept)
                counts["selected_items"] += len(kept)
                counts["max_candidates_per_step"] = max(
                    counts["max_candidates_per_step"], len(kept)
                )
    variants["precision"] = precision
    return variants, dict(counts)
