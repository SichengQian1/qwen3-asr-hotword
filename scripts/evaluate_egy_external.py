#!/usr/bin/env python3
"""Evaluate two external Egyptian Arabic WAV/TXT sets with the frozen epoch-29 retriever."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from qwen_hotword.evaluation.backend_comparison import block_legacy_qwen_vllm_registration
from qwen_hotword.evaluation.external_egy import GROUPS, diagnostics, scan
from qwen_hotword.inference.external_keyword_retrieval import _retrieve_waveform
from qwen_hotword.inference.stream_context_contract import MODES, audio_prefixes
from qwen_hotword.phonemes.coverage import load_phoneme_vocab
from qwen_hotword.phonemes.mfa_v03_assets import pin, sha, write_json
from qwen_hotword.training.stage_progress import stage_progress
from scripts.evaluate_egy_corpus_hotwords import fingerprint, load_detector, read, sealed
from scripts.export_egy_stream_delivery import build_delivery, publish
from scripts.label_arabic_native import exclusive_job
from scripts.run_egy_streaming_e2e import load_cell, save_cell


def assets(cfg: dict[str, Any]) -> dict[str, Any]:
    old = read(ROOT / cfg["stream_config"])
    corpus = read(ROOT / old["source_config"])
    review = read(ROOT / corpus["source_config"])
    expected = review["expected"]
    model = read(ROOT / corpus["encoder_plan"])["model"]
    source = Path(model["source"])
    table = ROOT / old["source_output"] / "table.json"
    head = ROOT / review["source_run"] / "head/ctc_head_best.pt"
    vocab = ROOT / review["vocab"]
    if (expected["best_epoch"], expected["time_upsampling_factor"], expected["num_classes"]) != (
        29,
        3,
        167,
    ):
        raise ValueError("requires EGY epoch29 x3, 167 classes")
    files = {str(source / k): v["sha256"] for k, v in model["files"].items()}
    files.update(
        {
            str(source / "model.safetensors"): expected["model_weight_sha256"],
            str(table): old["expected_table_sha256"],
            str(head): expected["checkpoint_sha256"],
            str(vocab): expected["vocab_sha256"],
        }
    )
    for path, checksum in files.items():
        pin(Path(path), checksum)
    code = [
        Path(__file__),
        ROOT / "scripts/evaluate_egy_corpus_hotwords.py",
        ROOT / "scripts/export_egy_stream_delivery.py",
        ROOT / "scripts/run_egy_streaming_e2e.py",
    ]
    code.extend(
        ROOT / "src/qwen_hotword" / name
        for name in (
            "evaluation/external_egy.py",
            "evaluation/egy_corpus_hotwords.py",
            "evaluation/egy_hotword_review.py",
            "inference/stream_context_contract.py",
            "inference/external_keyword_retrieval.py",
            "inference/streaming_backends.py",
            "hotwords/scoring.py",
            "hotwords/anchor_index.py",
            "modeling/audio_encoder.py",
            "modeling/ctc_head.py",
            "phonemes/coverage.py",
        )
    )
    return {
        "model": str(source),
        "head": str(head),
        "vocab": str(vocab),
        "table": str(table),
        "expected": expected,
        "table_sha256": old["expected_table_sha256"],
        "files": files,
        "code": {str(p): sha(p) for p in code},
    }


def retrieve(
    rows: list[dict[str, Any]], table: list[dict[str, Any]], source: dict[str, Any], out: Path
) -> tuple[dict[str, Any], dict[str, Any]]:
    vocab = load_phoneme_vocab(source["vocab"])
    detector = None
    computed = 0
    identity = fingerprint(source)

    def predict(row: dict[str, Any]) -> list[dict[str, Any]]:
        nonlocal detector, computed
        # One cache per audio content, not per transcript or filename.
        wav = Path(row["audio_path"])
        key = fingerprint([identity, row["audio_sha256"]])
        path = out / "prefixes" / (key + ".json")
        cell = load_cell(path, key)
        if cell is not None:
            return list(cell["prefixes"])
        if detector is None:
            with (
                stage_progress("加载 r15 Encoder 和英阿 ×3 第29轮"),
                block_legacy_qwen_vllm_registration(),
            ):
                detector = load_detector(Path(source["model"]), Path(source["head"]), table, vocab)
        prefixes = []
        for step in audio_prefixes(str(wav), row):
            pred = _retrieve_waveform(detector, step["waveform"], vocab, saved_raw_rank_depth=64)
            prefixes.append(
                {
                    "end_sample": step["model_input_samples"],
                    "selected_matches": pred["selected_matches"],
                }
            )
        pin(wav, row["audio_sha256"])
        save_cell(path, {"identity": key, "prefixes": prefixes})
        computed += 1
        return prefixes

    files, metrics = build_delivery(rows, table, predict, groups=GROUPS)
    metrics["computed_audio"] = computed
    metrics["reused_audio"] = len(rows) - computed
    return files, metrics


def print_metrics(report: dict[str, Any]) -> None:
    print("测试集 | 音频数 | 口径 | Top5 命中/目标 | Top7 命中/目标 | 无目标句出候选率(5/7)")
    for group, results in report["by_source"].items():
        for scope, label in (("last_context", "整段"), ("ever_delivered", "流式曾召回")):
            hits, rates = [], []
            for mode in MODES:
                metric = results[mode][scope]
                number = metric["expected_target_sample_pairs"]
                hits.append(
                    f"{metric['target_hits']}/{number} ({metric['target_recall']:.2%})"
                    if number
                    else "N/A (无匹配目标)"
                )
                rate = report["no_target"][group][mode][scope]["candidate_rate"]
                rates.append(f"{rate:.2%}" if rate is not None else "N/A")
            print(
                " | ".join(
                    [
                        group,
                        str(report["coverage"][group]["samples"]),
                        label,
                        *hits,
                        " / ".join(rates),
                    ]
                )
            )


def run(cfg: dict[str, Any], out: Path, gpu: int) -> dict[str, Any]:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    out.mkdir(parents=True, exist_ok=True)
    with exclusive_job(out):
        if not (out / "contract.json").exists() and any(
            p.name != "input_audit.json" for p in out.iterdir()
        ):
            raise ValueError(f"请用空目录或本轮原目录 --output-dir，保留已有文件 {out}")
        with stage_progress("核对上轮英阿模型、音素表和冻结的阿语热词表"):
            source = assets(cfg)
            table = read(Path(source["table"]))
        rows: list[dict[str, Any]] = []
        coverage = {}
        for group in GROUPS:
            root = Path(cfg["datasets"][group]).resolve()
            items, audit = scan(group, root, table)
            rows.extend(items)
            coverage[group] = audit
            print(
                group,
                json.dumps({**audit, "issues": audit["issues"][:3]}, ensure_ascii=False),
                flush=True,
            )
        if not rows:
            if not (out / "contract.json").exists():
                write_json(out / "input_audit.json", coverage)
            raise ValueError(f"两个目录均无可用音频对，请检查 {out / 'input_audit.json'}")
        contract = {
            "source": source,
            "datasets": cfg["datasets"],
            "selection": "all_paired",
            "rows_sha256": fingerprint(rows),
            "audit_sha256": fingerprint(coverage),
            "chunk_seconds": 2,
            "effect": "same-step",
            "retrieval": "operating_anchor64_top7",
            "qwen_decoder_used": False,
        }
        sealed(out / "contract.json", contract)
        sealed(out / "inputs.json", rows)
        write_json(out / "input_audit.json", coverage)
        files, metrics = retrieve(rows, table, source, out)
        with stage_progress("核对两组召回分母、逐条结果和流式交付"):
            details, negatives = diagnostics(rows, table, files["stream_contexts.json"])
            for group, audit in coverage.items():
                for mode in MODES:
                    for metric in metrics["by_source"][group][mode].values():
                        if metric["expected_target_sample_pairs"] != audit["target_pairs"]:
                            raise ValueError(f"{group} 目标分母不一致")
            for path, digest in {**source["files"], **source["code"]}.items():
                pin(Path(path), digest)
            write_json(out / "details.json", details)
            write_json(out / "unmatched.json", [d for d in details if not d["targets"]])
            archive = publish(out, files)
            report = {
                "status": "needs_review"
                if any(a["issues"] or not a["target_pairs"] for a in coverage.values())
                else "completed",
                "output_dir": str(out),
                "physical_gpu": gpu,
                **source["expected"],
                "table_sha256": source["table_sha256"],
                "table_entries": len(table),
                "active_entries": sum(t["pronunciation"]["status"] == "active" for t in table),
                "contract_sha256": sha(out / "contract.json"),
                "coverage": {g: {**a, "issues": len(a["issues"])} for g, a in coverage.items()},
                "metrics_scope": "exact table surface in TXT, unique per utterance",
                "qwen_decoder_used": False,
                "chunk_seconds": 2,
                "effect": "same-step",
                **metrics,
                "no_target": negatives,
                "delivery_zip": str(archive),
                "delivery_zip_sha256": sha(archive),
            }
            write_json(out / "report.json", report)
        return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=4)
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs/egy_external_retrieval.workzone.json"
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    try:
        cfg = read(args.config)
        out = (args.output_dir or ROOT / cfg["output"]).resolve()
        report = run(cfg, out, args.gpu)
        print_metrics(report)
        print(f"{report['status']}  报告 {out / 'report.json'}  流式交付 {report['delivery_zip']}")
        if report["status"] == "needs_review":
            print(f"输入异常或整组无目标，请查看 {out / 'input_audit.json'} 和 unmatched.json")
        return 0
    except Exception as exc:
        print(json.dumps({"status": "failed", "error": str(exc)}, ensure_ascii=False), flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
