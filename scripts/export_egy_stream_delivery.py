#!/usr/bin/env python3
"""Complete missing EGY causal prefixes and export Top5/7; never run the ASR decoder."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from qwen_hotword.evaluation.egy_corpus_hotwords import (
    RATIOS,
    expected_ids,
    order_key,
    phrase_present,
)
from qwen_hotword.inference.stream_context_contract import MODES, boundaries, validate_contexts
from qwen_hotword.phonemes.mfa_v03_assets import pin, sha, write_json
from qwen_hotword.training.stage_progress import stage_progress
from scripts import run_egy_streaming_e2e as stream
from scripts.evaluate_egy_corpus_hotwords import fingerprint, read
from scripts.label_arabic_native import exclusive_job


def build_delivery(
    rows: list[dict[str, Any]],
    table: list[dict[str, Any]],
    get_prefixes: Callable[[dict[str, Any]], list[dict[str, Any]]],
    *,
    groups: tuple[str, ...] = tuple(RATIOS),
) -> tuple[dict[str, Any], dict[str, Any]]:
    contexts: dict[str, Any] = {m: {} for m in MODES}
    durations: dict[str, Any] = {}
    manifest: dict[str, Any] = {}
    lookup = {entry["id"]: entry for entry in table}
    if len(lookup) != len(table):
        raise ValueError("duplicate table IDs")
    seen: set[str] = set()
    scores: list[dict[str, Any]] = []
    prefix_count = 0
    with stage_progress(
        "Export real 2s candidates and tail boundaries", total=len(rows), every=50
    ) as tick:
        for n, row in enumerate(rows, 1):
            uid, group = row["id"], row["source_group"]
            if uid in seen or group not in groups or row["language"] != "ar":
                raise ValueError("duplicate ID, unknown source or non-Arabic input")
            seen.add(uid)
            duration = row["duration_seconds"]
            if not math.isfinite(duration) or duration <= 0:
                raise ValueError("invalid audio duration")
            key = f"egy_{group}@@ar"
            durations.setdefault(key, {})[uid] = duration
            manifest.setdefault(key, {})[uid] = {
                "sample_id": uid,
                "audio_path": row["audio_path"],
                "audio_sha256": row["audio_sha256"],
                "duration_seconds": duration,
                "language": "ar",
                "source_group": group,
            }
            prefixes = get_prefixes(row)
            if not prefixes:
                raise ValueError(f"missing prefixes: {uid}")
            ends = [p["end_sample"] for p in prefixes]
            if any(type(e) is not int for e in ends) or ends != list(boundaries(ends[-1], 16000)):
                raise ValueError(f"noncausal/missing 2s boundary: {uid}")
            if abs(ends[-1] / 16000 - duration) > 1 / 16000 + 1e-8:
                raise ValueError(f"prefix tail duration mismatch: {uid}")
            steps, step_ids = [], []
            for prefix in prefixes:
                matches = prefix["selected_matches"]
                if not isinstance(matches, list) or len(matches) > 7:
                    raise ValueError("expected operating Top7 candidates")
                candidates, ids = [], []
                for match in matches:
                    entry = lookup.get(match["hotword_id"])
                    if (
                        entry is None
                        or entry["pronunciation"]["status"] != "active"
                        or match["surface"] != entry["surface"]
                        or match["hotword_id"] in ids
                    ):
                        raise ValueError("candidate differs from frozen active table")
                    # Use exactly the fixed pronunciation used to build the detector index.
                    candidates.append(
                        {
                            "word": entry["surface"],
                            "phoneme": " ".join(entry["pronunciation"]["label"]["phones"]),
                            "score": match["score"],
                        }
                    )
                    ids.append(match["hotword_id"])
                steps.append(candidates)
                step_ids.append(ids)
            prefix_count += len(steps)
            gold = expected_ids(row["text"], table)
            present = {t["id"] for t in table if phrase_present(row["text"], t["surface"])}
            score: dict[str, Any] = {"group": group, "gold": gold, "present": present}
            for mode, k in MODES.items():
                contexts[mode].setdefault(key, {})[uid] = [step[:k] for step in steps]
                score[mode] = {
                    "last_context": set(step_ids[-1][:k]),
                    "ever_delivered": {i for step in step_ids for i in step[:k]},
                }
            scores.append(score)
            tick(n)
    validation = validate_contexts(contexts, durations)

    def summarize(items: list[dict[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        denominator = sum(len(item["gold"]) for item in items)
        for mode in MODES:
            result[mode] = {}
            for scope in ("last_context", "ever_delivered"):
                hits = sum(len(item["gold"] & item[mode][scope]) for item in items)
                result[mode][scope] = {
                    "sample_count": len(items),
                    "expected_target_sample_pairs": denominator,
                    "target_hits": hits,
                    "target_recall": hits / denominator if denominator else None,
                    "selected_word_sample_pairs": sum(len(item[mode][scope]) for item in items),
                    "words_absent_from_full_reference": sum(
                        len(item[mode][scope] - item["present"]) for item in items
                    ),
                }
        return result

    files = {
        "stream_contexts.json": contexts,
        "durations.json": durations,
        "audio_manifest.json": manifest,
    }
    report = {
        "sample_count": len(rows),
        "prefix_count": prefix_count,
        "schema_validation": validation,
        "all": summarize(scores),
        "by_source": {g: summarize([s for s in scores if s["group"] == g]) for g in groups},
    }
    return files, report


def publish(source: Path, files: dict[str, Any]) -> Path:
    """Deterministic, no overwrite: retries accept only identical existing delivery files."""
    destination = source / "delivery"
    destination.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=source, prefix=".egy-delivery-") as tmp:
        staging = Path(tmp)
        for name, value in files.items():
            (staging / name).write_text(
                json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False),
                encoding="utf-8",
            )
        with zipfile.ZipFile(staging / "delivery.zip", "w") as archive:
            for name in sorted(files):
                member = zipfile.ZipInfo("delivery/" + name)
                member.compress_type = zipfile.ZIP_DEFLATED
                archive.writestr(member, (staging / name).read_bytes())
        with zipfile.ZipFile(staging / "delivery.zip") as archive:
            if archive.testzip() is not None:
                raise ValueError("ZIP validation failed")
        targets = {name: destination / name for name in files}
        targets["delivery.zip"] = source / "delivery.zip"
        for name, target in targets.items():
            if target.exists():
                pin(target, sha(staging / name))
        for name, target in targets.items():
            try:
                os.link(staging / name, target)
            except FileExistsError:
                pin(target, sha(staging / name))
    return source / "delivery.zip"


def run(source: Path, gpu: int, export_only: bool = False) -> dict[str, Any]:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    if not (source / "contract.json").is_file():
        raise ValueError("缺少原阿语流式运行 contract.json；请用 --source-run 指向已有运行目录")
    with exclusive_job(source):
        with stage_progress("Verify frozen EGY epoch29, table and original audio selection"):
            contract, rows, table = stream.selection(source, "full")
            cfg = read(ROOT / "configs/egy_streaming_e2e.workzone.json")
            if contract["config"] != cfg or cfg["chunk_seconds"] != 2:
                raise ValueError("streaming configuration differs from approved EGY run")
            review = read(ROOT / "configs/egy_hotword_review.workzone.json")
            if contract["expected"] != review["expected"]:
                raise ValueError("expected epoch29 x3 identity changed")
            stream.inputs_unchanged(contract)
            corpus = ROOT / cfg["source_output"]
            for name in ("table.json", "selected_audio.json"):
                path = corpus / name
                pin(path, contract["inputs"][str(path)])
            pin(corpus / "table.json", cfg["expected_table_sha256"])
            if (
                len(rows) != cfg["expected_samples"]
                or sum(len(expected_ids(row["text"], table)) for row in rows)
                != cfg["expected_target_pairs"]
            ):
                raise ValueError("sample count or full target denominator changed")
            contract_sha = sha(source / "contract.json")
        if not export_only:
            # Lazy detector construction: if all cells exist, this never loads Qwen or uses GPU.
            stream.prefix_worker(source, "full")
        cache_hashes = {}

        def load(row: dict[str, Any]) -> list[dict[str, Any]]:
            path = source / "prefixes" / (order_key(row["id"]) + ".json")
            cell = stream.load_cell(path, stream.row_identity(source, row))
            if cell is None:
                raise ValueError("missing prefix cache; rerun without --export-only: " + row["id"])
            pin(Path(row["audio_path"]), row["audio_sha256"])
            cache_hashes[path.name] = sha(path)
            return list(cell["prefixes"])

        files, metrics = build_delivery(rows, table, load)
        with stage_progress("Recheck inputs and package downstream delivery"):
            pin(source / "contract.json", contract_sha)
            stream.inputs_unchanged(contract)
            for name, checksum in cache_hashes.items():
                pin(source / "prefixes" / name, checksum)
            archive = publish(source, files)
            report = {
                "status": "completed",
                "effect": "same-step",
                "chunk_seconds": 2,
                "audio": "original_no_added_noise",
                "qwen_decoder_used": False,
                "source_run": str(source),
                "contract_sha256": contract_sha,
                **contract["expected"],
                "table_sha256": cfg["expected_table_sha256"],
                "selection": contract["selection"],
                **metrics,
                "metrics_scope": "CTC retrieval only; not final ASR keyword recall",
                "evaluation_scope": contract["evaluation_scope"],
                "word_timestamps_available": False,
                "prefix_cache_sha256": fingerprint(cache_hashes),
                "delivery": {name: sha(source / "delivery" / name) for name in files},
                "delivery_zip": str(archive),
                "delivery_zip_sha256": sha(archive),
                "exporter_sha256": sha(Path(__file__)),
            }
            write_json(source / "delivery_report.json", report)
        return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=4)
    parser.add_argument("--source-run", type=Path)
    parser.add_argument(
        "--export-only", action="store_true", help="CPU only; fail if prefixes missing"
    )
    args = parser.parse_args()
    cfg = read(ROOT / "configs/egy_streaming_e2e.workzone.json")
    source = (args.source_run or ROOT / cfg["output"]).resolve()
    try:
        result = run(source, args.gpu, args.export_only)
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
        return 0
    except Exception as error:
        print(json.dumps({"status": "failed", "error": str(error)}, ensure_ascii=False), flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
