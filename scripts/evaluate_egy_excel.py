#!/usr/bin/env python3
"""Rebuild the shared Arabic index from both recording workbooks and evaluate epoch 29."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from qwen_hotword.evaluation.egy_excel_targets import assigned_recall, candidates, link_recordings
from qwen_hotword.evaluation.egy_xlsx import read_sheets
from qwen_hotword.evaluation.external_egy import GROUPS, diagnostics, scan
from qwen_hotword.inference.stream_context_contract import MODES
from qwen_hotword.phonemes.mfa_v03_assets import pin, sha, write_json
from qwen_hotword.training.stage_progress import stage_progress
from scripts.evaluate_egy_corpus_hotwords import read, sealed
from scripts.evaluate_egy_external import print_metrics, retrieve
from scripts.export_egy_stream_delivery import publish
from scripts.label_arabic_native import exclusive_job

CONFIG = ROOT / "configs/egy_excel_retrieval.workzone.json"
MOUNTINFO = Path("/proc/self/mountinfo")


def output_storage(cfg: dict[str, Any]) -> Path:
    """Resolve only the migrated NFS export or an independently verified bind of it."""
    if Path.cwd() != ROOT or str(ROOT) != cfg["project"]:
        raise ValueError(f"请在容器项目目录执行 {cfg['project']}")
    primary = Path(cfg["outputs_root"])
    expected = cfg["nfs_export"] + "/" + "/".join(primary.parts[-3:])
    mounts = [line.split() for line in MOUNTINFO.read_text(errors="surrogateescape").splitlines()]
    for path in (primary, ROOT / "outputs"):
        if not path.is_dir() or path.resolve() != path:
            continue
        stat = path.stat()
        device = f"{os.major(stat.st_dev)}:{os.minor(stat.st_dev)}"
        matching = [m for m in mounts if path.is_relative_to(m[4]) and m[2] == device]
        if not matching:
            continue
        m = max(matching, key=lambda fields: len(fields[4]))
        if m[-3] != "nfs4" or any("rw" not in flag.split(",") for flag in (m[5], m[-1])):
            continue
        # Docker may expose only the bind. Compare the exact server path in both cases.
        suffix = Path(m[3]) / path.relative_to(m[4])
        remote = m[-2].rstrip("/") + suffix.as_posix().rstrip("/")
        if remote != expected:
            continue
        if path != primary and (
            m[4] != str(path) or (primary.is_dir() and not path.samefile(primary))
        ):
            continue
        with tempfile.TemporaryDirectory(dir=path, prefix=".egy-excel-probe-") as d:
            probe = Path(d) / "test"
            probe.write_bytes(b"104")
            if probe.read_bytes() != b"104":
                raise OSError("104 读写核对失败")
        print(f"104 存储核验通过 {path} -> {m[-2]}", flush=True)
        return path
    raise ValueError(f"当前容器未核实可写的 104 NFS4 目录，请检查挂载 {primary}")


def assets(cfg: dict[str, Any], storage: Path) -> dict[str, Any]:
    corpus_path = ROOT / cfg["corpus_config"]
    corpus = read(corpus_path)
    review = read(ROOT / corpus["source_config"])
    expected = review["expected"]
    plan = storage / Path(corpus["encoder_plan"]).relative_to("outputs")
    model = read(plan)["model"]
    source = Path(model["source"])
    head = storage / Path(review["source_run"]).relative_to("outputs") / "head/ctc_head_best.pt"
    vocab = ROOT / review["vocab"]
    if (expected["best_epoch"], expected["time_upsampling_factor"], expected["num_classes"]) != (
        29,
        3,
        167,
    ):
        raise ValueError("需要纯埃及语料 ×3 第29轮，167类英阿音素表")
    files = {str(source / name): record["sha256"] for name, record in model["files"].items()}
    files.update(
        {
            str(head): expected["checkpoint_sha256"],
            str(vocab): expected["vocab_sha256"],
            str(source / "model.safetensors"): expected["model_weight_sha256"],
        }
    )
    for path, checksum in files.items():
        pin(Path(path), checksum)
    inputs = [
        plan,
        corpus_path,
        ROOT / corpus["source_config"],
        ROOT / corpus["frontend_config"],
        ROOT / corpus["pronunciation_policy"],
        Path(__file__),
        *(Path(p) for p in cfg["workbooks"].values()),
        *(
            ROOT / "scripts" / name
            for name in (
                "evaluate_egy_external.py",
                "evaluate_egy_corpus_hotwords.py",
                "export_egy_stream_delivery.py",
                "run_egy_streaming_e2e.py",
            )
        ),
        *(
            ROOT / "src/qwen_hotword" / name
            for name in (
                "evaluation/egy_excel_targets.py",
                "evaluation/egy_xlsx.py",
                "evaluation/external_egy.py",
                "evaluation/egy_corpus_hotwords.py",
                "evaluation/egy_hotword_review.py",
                "phonemes/arabic_pronunciation.py",
                "phonemes/arabic_native.py",
                "inference/stream_context_contract.py",
                "inference/external_keyword_retrieval.py",
                "inference/streaming_backends.py",
                "hotwords/scoring.py",
                "hotwords/anchor_index.py",
                "modeling/audio_encoder.py",
                "modeling/ctc_head.py",
                "phonemes/coverage.py",
            )
        ),
    ]
    return {
        "model": str(source),
        "head": str(head),
        "vocab": str(vocab),
        "expected": expected,
        "files": files | {str(p): sha(p) for p in inputs},
    }


def phonemize(out: Path, corpus_path: Path) -> None:
    """Use the trained EGY frontend, with the original isolated-term activation rules."""
    corpus = read(corpus_path)
    frontend = read(ROOT / corpus["frontend_config"])
    python = ROOT / frontend["runtime"] / "bin/python"
    data = ROOT / frontend["assets"]
    if not (data / "catalogue.json").is_file():
        # Put the optional local CAMeL catalogue in this run, not in the model mount.
        local = out / "calima"
        local.mkdir(exist_ok=True)
        for name in ("morphology_db", "disambig_mle"):
            path = local / name
            if not path.exists():
                path.symlink_to(data / name, target_is_directory=True)
            if not path.samefile(data / name):
                raise ValueError(f"CALIMA 数据目录异常 {path}")
        frontend["assets"] = str(local)
        sealed(out / "frontend.json", frontend)
        corpus["frontend_config"] = str(out / "frontend.json")
        corpus_path = out / "pronunciation_config.json"
        sealed(corpus_path, corpus)
    subprocess.run(
        [
            str(python),
            "-u",
            "-B",
            str(ROOT / "scripts/evaluate_egy_corpus_hotwords.py"),
            "--phonemize-only",
            "--config",
            str(corpus_path),
            "--output-dir",
            str(out),
        ],
        check=True,
    )


def build_index(
    cfg: dict[str, Any], out: Path
) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]], dict[str, Any]]:
    with stage_progress("读取两个 Excel 的目标词和录音句"):
        books = {g: read_sheets(Path(cfg["workbooks"][g]), g) for g in GROUPS}
        terms = candidates(books)
        sealed(out / "candidates.json", terms)
        print(f"四张表合并去重后共 {len(terms)} 个热词", flush=True)
    with stage_progress("用已有 CALIMA 埃及前端标注联合词表"):
        phonemize(out, ROOT / cfg["corpus_config"])
    table = read(out / "table.json")
    if [{k: v for k, v in t.items() if k != "pronunciation"} for t in table] != terms:
        raise ValueError("发音词表和 Excel 词条不一致")
    table_sha256 = sha(out / "table.json")
    sealed(out / "table_identity.json", {"sha256": table_sha256})
    inactive = [
        {"surface": t["surface"], "reason": t["pronunciation"]["reason"], "sources": t["sources"]}
        for t in table
        if t["pronunciation"]["status"] != "active"
    ]
    summary = {
        "rows_by_sheet": {
            g: dict(Counter(r["sheet"] for r in records)) for g, records in books.items()
        },
        "table_entries": len(table),
        "active_entries": len(table) - len(inactive),
        "inactive_reasons": dict(Counter(t["reason"].split(":")[0] for t in inactive)),
        "table_sha256": table_sha256,
    }
    write_json(out / "inactive.json", inactive)
    write_json(out / "table_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    if not summary["active_entries"]:
        raise ValueError(f"没有可检索发音，请检查 {out / 'inactive.json'}")
    return books, table, summary


def evaluate(cfg: dict[str, Any], storage: Path, out: Path, gpu: int) -> dict[str, Any]:
    with stage_progress("核对 r15-5100 和英阿 ×3 第29轮及 Excel 身份"):
        source = assets(cfg, storage)
        sealed(
            out / "contract.json",
            {
                "config": cfg,
                "source": source,
                "effect": "same-step",
                "chunk_seconds": 2,
                "pronunciation": "ar_egy isolated",
                "qwen_decoder_used": False,
            },
        )
    books, table, summary = build_index(cfg, out)
    rows, audit = [], {}
    for group in GROUPS:
        items, info = scan(group, Path(cfg["datasets"][group]), table)
        info.update(link_recordings(group, items, books[group], table))
        audit[group] = info
        rows.extend(items)
        print(group, json.dumps({**info, "issues": info["issues"][:3]}, ensure_ascii=False))
    sealed(out / "inputs.json", rows)
    write_json(out / "input_audit.json", audit)
    if not rows:
        raise ValueError(f"没有可评测的 WAV/TXT，请检查 {out / 'input_audit.json'}")
    files, metrics = retrieve(rows, table, {**source, "table_sha256": summary["table_sha256"]}, out)
    with stage_progress("核对 Excel 指定目标、全文召回率和流式交付"):
        details, negatives = diagnostics(rows, table, files["stream_contexts.json"])
        designated = assigned_recall(rows, details)
        for group, info in audit.items():
            for mode in MODES:
                for score in metrics["by_source"][group][mode].values():
                    if score["expected_target_sample_pairs"] != info["target_pairs"]:
                        raise ValueError(f"{group} 全文目标分母不一致")
                for score in designated["by_source"][group][mode].values():
                    if score["expected_target_sample_pairs"] != info["assigned_samples"]:
                        raise ValueError(f"{group} 指定目标分母不一致")
        for path, digest in source["files"].items():
            pin(Path(path), digest)
        pin(out / "table.json", summary["table_sha256"])
        write_json(out / "details.json", details)
        write_json(out / "unassigned.json", [r for r in details if not r["assignment"]])
        write_json(out / "unmatched.json", [r for r in details if not r["targets"]])
        archive = publish(out, files)
        review = any(
            a["issues"] or a["unassigned_samples"] or not a["samples"] or not a["target_pairs"]
            for a in audit.values()
        )
        report = {
            "status": "needs_review" if review else "completed",
            "output_dir": str(out),
            "physical_gpu": gpu,
            **source["expected"],
            **summary,
            "contract_sha256": sha(out / "contract.json"),
            "inputs_sha256": sha(out / "inputs.json"),
            "workbooks_sha256": {g: source["files"][p] for g, p in cfg["workbooks"].items()},
            "coverage": {g: {**a, "issues": len(a["issues"])} for g, a in audit.items()},
            "metrics_scope": "by_source = all TXT targets, assigned = Excel target only",
            "assigned": designated,
            **metrics,
            "no_target": negatives,
            "qwen_decoder_used": False,
            "chunk_seconds": 2,
            "effect": "same-step",
            "delivery_zip": str(archive),
            "delivery_zip_sha256": sha(archive),
        }
        write_json(out / "report.json", report)
    return report


def print_results(report: dict[str, Any]) -> None:
    print("Excel 指定词 | 已对应录音/有效录音 | 口径 | Top5 | Top7")
    for group, results in report["assigned"]["by_source"].items():
        audit = report["coverage"][group]
        n = audit["assigned_samples"]
        for scope, label in (("last_context", "整段"), ("ever_delivered", "流式曾召回")):
            counts = [results[m][scope]["target_hits"] for m in MODES]
            ratios = [f"{h}/{n} ({h / n:.2%})" if n else "N/A" for h in counts]
            print(" | ".join([group, f"{n}/{audit['samples']}", label, *ratios]))
    print("沿用上次口径，统计 TXT 全文出现的表内热词")
    print_metrics(report)
    if report["status"] == "needs_review":
        print("配对或指定目标覆盖需核对，详见 input_audit.json 和 unassigned.json")
    print(f"报告 {report['output_dir']}/report.json\n下游交付 {report['delivery_zip']}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=4)
    parser.add_argument("--run-name", help="104 outputs 内的新运行目录名")
    args = parser.parse_args()
    try:
        cfg = read(CONFIG)
        storage = output_storage(cfg)
        name = args.run_name or cfg["run_name"]
        if not re.fullmatch(r"egy_ep29_excel_[A-Za-z0-9_-]+", name):
            raise ValueError("请使用以 egy_ep29_excel_ 开头的运行目录名")
        out = storage / name
        if out.resolve() != out or out.is_mount():
            raise ValueError(f"异常的输出目录 {out}")
        with exclusive_job(out):
            out.mkdir(exist_ok=True)
            if not (out / "contract.json").exists() and any(
                p.name not in {"runtime", "contract.json.pending"} for p in out.iterdir()
            ):
                raise ValueError(f"请用新的 --run-name，已有目录 {out}")
            runtime = out / "runtime"
            runtime.mkdir(exist_ok=True)
            os.environ.update(
                CUDA_VISIBLE_DEVICES=str(args.gpu),
                HF_HUB_OFFLINE="1",
                TRANSFORMERS_OFFLINE="1",
                TMPDIR=str(runtime),
                XDG_CACHE_HOME=str(runtime),
                HF_HOME=str(runtime / "hf"),
                CUDA_CACHE_PATH=str(runtime / "cuda"),
                NUMBA_CACHE_DIR=str(runtime / "numba"),
            )
            tempfile.tempdir = str(runtime)
            print_results(evaluate(cfg, storage, out, args.gpu))
        return 0
    except Exception as exc:
        print(json.dumps({"status": "failed", "error": str(exc)}, ensure_ascii=False), flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
