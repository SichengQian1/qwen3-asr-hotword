#!/usr/bin/env python3
"""Re-filter a completed Egyptian Excel delivery on CPU. No new audio or model reads."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from qwen_hotword.evaluation.egy_precision import MODE, POLICY, Record, build_variants, excel_twins
from qwen_hotword.evaluation.egy_precision_metrics import score_variants
from qwen_hotword.evaluation.external_egy import GROUPS
from qwen_hotword.inference.stream_context_contract import validate_contexts
from qwen_hotword.phonemes.mfa_v03_assets import pin, sha
from qwen_hotword.training.stage_progress import stage_progress
from scripts.evaluate_egy_corpus_hotwords import read, sealed
from scripts.evaluate_egy_excel import CONFIG, output_storage
from scripts.export_egy_stream_delivery import publish
from scripts.label_arabic_native import exclusive_job

OUTPUT = "egy_ep29_excel_precision_v1"
MEMBERS = ("stream_contexts.json", "durations.json", "audio_manifest.json")


def load_source(
    source: Path, cfg: Record
) -> tuple[Record, Record, list[Record], list[Record], Record]:
    report_path = source / "report.json"
    identity = {"report.json": sha(report_path)}
    report = read(report_path)
    if report["status"] not in {"completed", "needs_review"}:
        raise ValueError("原 Excel 评测未结束")
    identity.update(
        {
            "contract.json": report["contract_sha256"],
            "table.json": report["table_sha256"],
            "inputs.json": report["inputs_sha256"],
            "delivery.zip": report["delivery_zip_sha256"],
        }
    )
    for name, checksum in identity.items():
        pin(source / name, checksum)
    contract = read(source / "contract.json")
    expected = read(ROOT / read(ROOT / cfg["corpus_config"])["source_config"])["expected"]
    if (
        contract["config"] != cfg
        or contract["source"]["expected"] != expected
        or any(report[k] != value for k, value in expected.items())
        or any(
            record["effect"] != "same-step"
            or record["chunk_seconds"] != 2
            or record["qwen_decoder_used"]
            for record in (report, contract)
        )
    ):
        raise ValueError("需要原 Excel ×3 第29轮的 2 秒 same-step 检索结果")
    with ZipFile(source / "delivery.zip") as archive:
        if sorted(archive.namelist()) != sorted("delivery/" + name for name in MEMBERS):
            raise ValueError("原始交付文件清单不符")
        files = {name: json.loads(archive.read("delivery/" + name)) for name in MEMBERS}
    durations = files["durations.json"]
    validation = validate_contexts(files["stream_contexts.json"], durations)
    rows, table = read(source / "inputs.json"), read(source / "table.json")
    if (
        validation["unique_utterances"] != len(rows)
        or report["sample_count"] != len(rows)
        or len({r["id"] for r in rows}) != len(rows)
        or not rows
    ):
        raise ValueError("原始样本数量或 ID 异常")
    manifest: Record = {}
    for row in rows:
        group, uid = row["source_group"], row["id"]
        key = f"egy_{group}@@ar"
        if (
            group not in GROUPS
            or row["language"] != "ar"
            or durations[key][uid] != row["duration_seconds"]
        ):
            raise ValueError(f"音频分组或时长不符 {uid}")
        manifest.setdefault(key, {})[uid] = {
            "sample_id": uid,
            **{
                k: row[k]
                for k in (
                    "audio_path",
                    "audio_sha256",
                    "duration_seconds",
                    "language",
                    "source_group",
                )
            },
        }
    if manifest != files["audio_manifest.json"]:
        raise ValueError("原始音频清单和 inputs.json 不一致")
    return report, identity, rows, table, files


def check_baseline(report: Record, baseline: Record) -> None:
    """Do not let unassigned or inactive targets quietly drop out of a comparison."""
    for group, scopes in baseline["by_source"].items():
        for scope, current in scopes.items():
            original = report["by_source"][group][MODE][scope]
            assigned = report["assigned"]["by_source"][group][MODE][scope]
            if (
                any(
                    current[field] != original[field]
                    for field in (
                        "sample_count",
                        "expected_target_sample_pairs",
                        "target_hits",
                        "selected_word_sample_pairs",
                        "words_absent_from_full_reference",
                    )
                )
                or current["assigned_samples"] != assigned["expected_target_sample_pairs"]
                or current["assigned_hits"] != assigned["target_hits"]
            ):
                raise ValueError(f"旧 Top5 统计复算不一致 {group}/{scope}")


def export(source: Path, out: Path, cfg: Record) -> Record:
    if source == out or any(p.resolve() != p or p.is_mount() for p in (source, out)):
        raise ValueError("需要独立的原评测和交付目录")
    with stage_progress("核对原 Excel 评测、词表、音频清单和流式边界"):
        original, identity, rows, table, files = load_source(source, cfg)
    with stage_progress(f"筛选 {len(rows):,} 条录音的 Top5，逐步去重并核验跨步冲突"):
        twins = excel_twins(table)
        variants, audit = build_variants(files["stream_contexts.json"][MODE], table, twins)
        if audit["boundaries"] != original["prefix_count"]:
            raise ValueError("流式步数异常")
        files["stream_contexts.json"] = {MODE: variants["precision"]}
    with stage_progress("对比原 Top5、两档阈值和最终交付，复算上轮指标"):
        scores = score_variants(rows, table, variants, twins)
        check_baseline(original, scores["baseline"])
    with stage_progress("发布独立的单模式流式交付包"):
        for name, checksum in identity.items():
            pin(source / name, checksum)
        contract = {
            "source_run": source.name,
            "source_sha256": identity,
            "policy": POLICY,
            "code_sha256": {
                name: sha(ROOT / name)
                for name in (
                    "scripts/export_egy_precision.py",
                    "src/qwen_hotword/evaluation/egy_precision.py",
                    "src/qwen_hotword/evaluation/egy_precision_metrics.py",
                )
            },
        }
        sealed(out / "contract.json", contract)
        archive = publish(out, files)
        result = {
            "status": original["status"],
            "source_run": source.name,
            "contract_sha256": sha(out / "contract.json"),
            "sample_count": len(rows),
            "coverage": original["coverage"],
            "qwen_decoder_used": False,
            "effect": "same-step",
            "chunk_seconds": 2,
            "policy": POLICY,
            "audit": audit,
            "variants": scores,
            "delivery_zip": str(archive),
            "delivery_zip_sha256": sha(archive),
        }
        sealed(out / "report.json", result)
        return result


def print_results(report: Record) -> None:
    def rate(value: float | None) -> str:
        return f"{value:.2%}" if value is not None else "N/A"

    print(
        "末步 | 策略 | in-ref | 平均候选 | 空候选句数 | Excel指定词召回 | TXT全文召回"
        " | 目标与孪生词同出句数 | 只出孪生词句数"
    )
    for group in GROUPS:
        for variant, scores in report["variants"].items():
            if group not in scores["by_source"]:
                continue
            s = scores["by_source"][group]["last_context"]
            pair_counts = (
                f"{s['target_and_twin_samples']} | {s['twin_only_samples']}"
                if group == "homophones"
                else "— | —"
            )
            print(
                f"{group} | {variant} | {rate(s['in_ref_rate'])} | {s['mean_candidates']:.2f} | "
                f"{s['empty_samples']} | {rate(s['assigned_recall'])} | "
                f"{rate(s['target_recall'])} | {pair_counts}"
            )
    if report["status"] == "needs_review":
        print("沿用原评测需复核状态，配对覆盖见报告 coverage")
    print(f"交付模式 {MODE}，仅发送 precision 这一组，未运行下游 ASR")
    print(
        f"交付 {report['delivery_zip']}\n报告 {Path(report['delivery_zip']).parent / 'report.json'}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", help="原 Excel 运行目录名，默认使用配置中记录的目录")
    parser.add_argument("--run-name", default=OUTPUT, help="新的 104 交付目录名")
    args = parser.parse_args()
    try:
        cfg = read(CONFIG)
        storage = output_storage(cfg)
        source_name = args.source_run or cfg["run_name"]
        if not re.fullmatch(r"egy_ep29_excel_[A-Za-z0-9_-]+", source_name) or not re.fullmatch(
            r"egy_ep29_excel_precision_[A-Za-z0-9_-]+", args.run_name
        ):
            raise ValueError("请使用 104 outputs 内的 Excel 运行目录名")
        out = storage / args.run_name
        with exclusive_job(out):
            print_results(export(storage / source_name, out, cfg))
        return 0
    except Exception as exc:
        print(json.dumps({"status": "failed", "error": str(exc)}, ensure_ascii=False), flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
