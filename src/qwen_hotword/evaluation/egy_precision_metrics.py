"""Score filtered Egyptian Top5 streams against the original TXT and Excel targets."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping
from typing import Any

from qwen_hotword.evaluation.egy_corpus_hotwords import phrase_present

Record = dict[str, Any]
Contexts = Mapping[str, Mapping[str, list[list[Record]]]]


def _pair(record: Record) -> tuple[str, str] | None:
    number = record.get("pair") or (record.get("code") or "")[:-1]
    return (record["sheet"], number) if number else None


def _summary(counts: Counter[str]) -> Record:
    n = counts["sample_count"]
    selected = counts["selected_word_sample_pairs"]
    present = selected - counts["words_absent_from_full_reference"]
    targets = counts["expected_target_sample_pairs"]
    assigned = counts["assigned_samples"]
    return {
        **counts,
        "in_ref_rate": present / selected if selected else None,
        "mean_candidates": selected / n,
        "nonempty_rate": (n - counts["empty_samples"]) / n,
        "target_recall": counts["target_hits"] / targets if targets else None,
        "assigned_recall": counts["assigned_hits"] / assigned if assigned else None,
    }


def score_variants(
    rows: list[Record],
    table: list[Record],
    variants: Mapping[str, Contexts],
    twins: Mapping[str, set[str]],
) -> dict[str, Record]:
    """Each scope counts a word once per recording. Twins never count as target hits."""
    surfaces = {entry["id"]: entry["surface"] for entry in table}
    pairs: dict[tuple[str, str], set[str]] = defaultdict(set)
    for entry in table:
        for source in entry.get("sources", []):
            if source["group"] == "homophones" and (pair := _pair(source)):
                pairs[pair].add(entry["surface"])
    totals: dict[str, dict[tuple[str, str | None, str], Counter[str]]] = {
        name: defaultdict(Counter) for name in variants
    }
    for row in rows:
        group, uid = row["source_group"], row["id"]
        key = f"egy_{group}@@ar"
        gold = {surfaces[i] for i in row["expected_ids"]}
        assignment = row["assignment"]
        target = assignment["surface"] if assignment else None
        siblings: set[str] = set()
        if group == "homophones" and target is not None:
            # One surface may participate in different pairs across Excel sheets.
            pair = _pair(assignment)
            if pair is None:
                siblings = twins.get(target, set()) - {target}
            elif len(pairs[pair]) == 2 and target in pairs[pair]:
                siblings = pairs[pair] - {target}
        sheets = (None, assignment["sheet"]) if assignment else (None,)
        streams = {name: contexts[key][uid] for name, contexts in variants.items()}
        baseline = {c["word"] for step in streams["baseline"] for c in step}
        # A nested short word can be present but excluded by the longest-match gold rule.
        present = {word for word in baseline if phrase_present(row["text"], word)}
        for name, steps in streams.items():
            last = {c["word"] for c in steps[-1]}
            ever = {c["word"] for step in steps for c in step}
            if not ever <= baseline:
                raise ValueError(f"{name} contains candidates outside baseline Top5 for {uid}")
            for scope, words in (("last_context", last), ("ever_delivered", ever)):
                hit = target in words
                twin = not siblings.isdisjoint(words)
                counts = {
                    "sample_count": 1,
                    "selected_word_sample_pairs": len(words),
                    "words_absent_from_full_reference": len(words - present),
                    "empty_samples": int(not words),
                    "expected_target_sample_pairs": len(gold),
                    "target_hits": len(gold & words),
                    "assigned_samples": int(target is not None),
                    "assigned_hits": int(hit),
                    "target_and_twin_samples": int(hit and twin),
                    "twin_only_samples": int(twin and not hit),
                }
                for sheet in sheets:
                    totals[name][group, sheet, scope].update(counts)

    results: dict[str, Record] = {}
    for name, buckets in totals.items():
        by_source: Record = {}
        by_sheet: Record = {}
        for (group, sheet, scope), total in buckets.items():
            sheets_for_group = by_sheet.setdefault(group, {})
            if sheet is None:
                by_source.setdefault(group, {})[scope] = _summary(total)
            else:
                sheets_for_group.setdefault(sheet, {})[scope] = _summary(total)
        results[name] = {"by_source": by_source, "by_sheet": by_sheet}
    return results
