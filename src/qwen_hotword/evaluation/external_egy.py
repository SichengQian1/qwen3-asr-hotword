"""Paired Egyptian Arabic WAV/TXT evaluation. Labels are only used for scoring."""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from qwen_hotword.evaluation.egy_corpus_hotwords import expected_ids
from qwen_hotword.inference.stream_context_contract import MODES
from qwen_hotword.phonemes.mfa_v03_assets import sha
from qwen_hotword.training.stage_progress import stage_progress

GROUPS = ("homophones", "keywords")


def pair_files(root: Path) -> tuple[list[tuple[Path, Path]], list[str]]:
    """Pair siblings first, then unique stems across separate wav/ and txt/ trees."""
    if not root.is_dir():
        raise FileNotFoundError(f"请检查容器挂载，找不到测试目录 {root}")
    paths: dict[str, dict[str, list[Path]]] = defaultdict(lambda: defaultdict(list))
    for p in sorted(root.rglob("*")):
        if p.suffix.lower() not in {".wav", ".txt"} or not p.is_file():
            continue
        rel = p.relative_to(root)
        if any(part.startswith(".") for part in rel.parts):
            continue
        paths[rel.with_suffix("").as_posix()][p.suffix.lower()].append(p)

    pairs: list[tuple[Path, Path]] = []
    remaining: dict[str, dict[str, list[Path]]] = defaultdict(lambda: defaultdict(list))
    issues: list[str] = []
    for files in paths.values():
        wav, txt = files[".wav"], files[".txt"]
        if len(wav) == len(txt) == 1:
            pairs.append((wav[0], txt[0]))
        else:
            for p in wav + txt:
                remaining[p.stem][p.suffix.lower()].append(p)
    for files in remaining.values():
        wav, txt = files[".wav"], files[".txt"]
        if len(wav) == len(txt) == 1:
            pairs.append((wav[0], txt[0]))
        else:
            issues.extend(f"unpaired_or_ambiguous: {p}" for p in wav + txt)
    return sorted(pairs), issues


def read_reference(path: Path) -> str:
    data = path.read_bytes()
    codec = "utf-16" if data.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
    text = data.decode(codec).strip()
    if not text or "\x00" in text:
        raise ValueError("empty or malformed reference")
    return text


def scan(
    group: str, root: Path, table: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    import soundfile as sf

    with stage_progress(f"{group} 配对 WAV 和 TXT"):
        pairs, issues = pair_files(root)
    rows: list[dict[str, Any]] = []
    active = {t["id"] for t in table if t["pronunciation"]["status"] == "active"}
    with stage_progress(f"{group} 核对音频及词表覆盖", total=len(pairs), every=100) as tick:
        for n, (wav, txt) in enumerate(pairs, 1):
            try:
                text = read_reference(txt)
                meta = sf.info(str(wav))
                if min(meta.frames, meta.samplerate, meta.channels) <= 0:
                    raise ValueError("invalid WAV metadata")
                uid = group + "/" + wav.relative_to(root).with_suffix("").as_posix()
                rows.append(
                    {
                        "id": uid,
                        "source_group": group,
                        "language": "ar",
                        "audio_path": str(wav),
                        "audio_sha256": sha(wav),
                        "frames": meta.frames,
                        "sample_rate": meta.samplerate,
                        "channels": meta.channels,
                        "duration_seconds": meta.frames / meta.samplerate,
                        "txt_path": str(txt),
                        "text": text,
                        "expected_ids": sorted(expected_ids(text, table)),
                    }
                )
            except (OSError, RuntimeError, ValueError) as exc:
                issues.append(f"{wav} / {txt}: {exc}")
            tick(n)
    targets = Counter(i for row in rows for i in row["expected_ids"])
    return rows, {
        "paired_files": len(pairs),
        "samples": len(rows),
        "hours": sum(r["duration_seconds"] for r in rows) / 3600,
        "duplicate_wav_copies": len(rows) - len({r["audio_sha256"] for r in rows}),
        "samples_without_target": sum(not r["expected_ids"] for r in rows),
        "distinct_targets": len(targets),
        "target_pairs": sum(targets.values()),
        "inactive_target_pairs": sum(count for i, count in targets.items() if i not in active),
        "issues": issues,
    }


def diagnostics(
    rows: list[dict[str, Any]], table: list[dict[str, Any]], contexts: dict[str, Any]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Audit exact lexical hits and candidate emission when no table term is in the TXT."""
    surfaces = {t["id"]: t["surface"] for t in table}
    details = []
    counts: Counter[tuple[str, str, str]] = Counter()
    negatives: Counter[str] = Counter()
    for row in rows:
        group = row["source_group"]
        gold = {surfaces[i] for i in row["expected_ids"]}
        if not gold:
            negatives[group] += 1
        item = {k: row[k] for k in ("id", "audio_path", "txt_path", "text")}
        item["targets"] = sorted(gold)
        for mode in MODES:
            steps = contexts[mode][f"egy_{group}@@ar"][row["id"]]
            item[mode] = {}
            for scope, timeline in (("last_context", steps[-1:]), ("ever_delivered", steps)):
                words = list(dict.fromkeys(m["word"] for step in timeline for m in step))
                if not gold and words:
                    counts[group, mode, scope] += 1
                item[mode][scope] = {
                    "words": words,
                    "hits": sorted(gold.intersection(words)),
                    "misses": sorted(gold.difference(words)),
                }
        details.append(item)
    summary: dict[str, Any] = {}
    for group in GROUPS:
        total = negatives[group]
        summary[group] = {}
        for mode in MODES:
            summary[group][mode] = {}
            for scope in ("last_context", "ever_delivered"):
                count = counts[group, mode, scope]
                summary[group][mode][scope] = {
                    "samples_without_target": total,
                    "with_candidates": count,
                    "candidate_rate": count / total if total else None,
                }
    return details, summary
