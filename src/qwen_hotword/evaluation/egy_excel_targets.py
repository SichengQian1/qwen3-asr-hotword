"""Build one retrieval vocabulary and link recordings to the intended spreadsheet rows."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter, defaultdict
from typing import Any

from qwen_hotword.evaluation.egy_corpus_hotwords import order_key
from qwen_hotword.evaluation.egy_hotword_review import tokens
from qwen_hotword.evaluation.external_egy import GROUPS
from qwen_hotword.inference.stream_context_contract import MODES

_CODE = re.compile(r"(?<![A-Z])(?:(?:EG|MS)\d{2,3}[AB]|(?:SW|MW)\d{4,})(?!\d)")
_FOLD = str.maketrans("إأآٱىة", "اااايه")


def candidates(books: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Deduplicate by the previous lexical matching policy, never by phone sequence."""
    entries: dict[tuple[str, ...], dict[str, Any]] = {}
    for group in GROUPS:
        for row in books[group]:
            surface = "".join(
                c
                for c in unicodedata.normalize("NFC", row["surface"])
                if unicodedata.category(c) != "Cf"
            ).strip()
            form = tokens(surface)
            if not form or not any(c.isalpha() for c in surface):
                raise ValueError(f"{group} {row['sheet']} {row['code']} 无有效词面")
            if form not in entries:
                entries[form] = {
                    "id": "egy_hw_" + order_key(" ".join(form))[:16],
                    "surface": surface,
                    "sources": [],
                }
            entries[form]["sources"].append(
                {"group": group, **{k: v for k, v in row.items() if k != "sentences"}}
            )
    return sorted(entries.values(), key=lambda entry: entry["id"])


def _sentence(text: str) -> str:
    # Only for linking a recording to a script, never used for retrieval or ID equality.
    text = text.split("<asr_text>")[-1]
    text = _CODE.sub(" ", text.upper())
    return " ".join(t for t in tokens(text) if t.isalnum())


def link_recordings(
    group: str, rows: list[dict[str, Any]], book: list[dict[str, Any]], table: list[dict[str, Any]]
) -> dict[str, Any]:
    """Accept an unambiguous script ID or whole sentence. Never infer gold from predictions."""
    by_code = {
        source["code"]: (source, entry)
        for entry in table
        for source in entry["sources"]
        if source["group"] == group
    }
    full: dict[str, set[str]] = defaultdict(set)
    folded: dict[str, set[str]] = defaultdict(set)
    for record in book:
        for text in record["sentences"].values():
            key = _sentence(text)
            if key:
                full[key].add(record["code"])
                folded[key.translate(_FOLD)].add(record["code"])
    methods: Counter[str] = Counter()
    for row in rows:
        key = _sentence(row["text"])
        ids = set(_CODE.findall((row["id"] + " " + row["text"]).upper()))
        matches = full.get(key) or folded.get(key.translate(_FOLD), set())
        method = "sentence" if key in full else "normalized_sentence"
        if ids and matches and not ids.intersection(matches):
            method = "conflict"
            found: set[str] = set()
        elif ids:
            found = ids.intersection(matches) if matches else ids
            method = "code_and_sentence" if matches else "code"
        else:
            found = matches
        assigned = None
        if len(found) == 1 and found <= by_code.keys():
            source, entry = by_code[next(iter(found))]
            assigned = {
                "code": source["code"],
                "sheet": source["sheet"],
                "row": source["row"],
                "pair": source["pair"],
                "surface": entry["surface"],
                "hotword_id": entry["id"],
                "active": entry["pronunciation"]["status"] == "active",
                "in_text_targets": entry["id"] in row["expected_ids"],
            }
        elif method != "conflict":
            method = "ambiguous" if len(found) > 1 else "unmatched"
        methods[method] += 1
        row["assignment"] = assigned
        row["assignment_method"] = method
    linked = [row["assignment"] for row in rows if row["assignment"]]
    return {
        "workbook_rows": len(book),
        "script_sentences": sum(len(r["sentences"]) for r in book),
        "assigned_samples": len(linked),
        "unassigned_samples": len(rows) - len(linked),
        "assigned_inactive": sum(not a["active"] for a in linked),
        "assigned_outside_text_targets": sum(not a["in_text_targets"] for a in linked),
        "methods": dict(methods),
    }


def assigned_recall(rows: list[dict[str, Any]], details: list[dict[str, Any]]) -> dict[str, Any]:
    """Count one designated target per linked recording, including inactive targets."""
    scores: dict[tuple[str, str, str], int] = Counter()
    totals: Counter[str] = Counter()
    sheets: dict[str, set[str]] = {g: set() for g in GROUPS}
    for row, detail in zip(rows, details, strict=True):
        if row["id"] != detail["id"]:
            raise ValueError("逐条交付与录音 ID 不一致")
        target = row["assignment"]
        detail["assignment"] = target
        detail["assignment_method"] = row["assignment_method"]
        if target is None:
            continue
        group = row["source_group"]
        sheets[group].add(target["sheet"])
        keys = (group, group + "/" + target["sheet"])
        totals.update(keys)
        for mode in MODES:
            for scope, result in detail[mode].items():
                result["assigned_hit"] = target["surface"] in result["words"]
                for key in keys:
                    scores[key, mode, scope] += int(result["assigned_hit"])

    def summary(key: str) -> dict[str, Any]:
        n = totals[key]
        result: dict[str, Any] = {}
        for mode in MODES:
            result[mode] = {}
            for scope in ("last_context", "ever_delivered"):
                hits = scores[key, mode, scope]
                result[mode][scope] = {
                    "target_hits": hits,
                    "expected_target_sample_pairs": n,
                    "target_recall": hits / n if n else None,
                }
        return result

    return {
        "by_source": {g: summary(g) for g in GROUPS},
        "by_sheet": {g: {s: summary(g + "/" + s) for s in sorted(sheets[g])} for g in GROUPS},
    }
