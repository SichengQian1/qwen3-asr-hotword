"""Benchmark CPU G2P, request queueing and offline index build for up to 4000 hotwords."""

from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(ROOT / "src"),
    str(ROOT / "examples/zh_en_ascend/live"),
    str(ROOT / "examples/zh_en_rag_kit"),
]
from run_delivery import registry
from store import BASE, Store

from qwen_hotword.evaluation import mfa_benchmark as bench
from qwen_hotword.evaluation.mfa_load import Monitor, Stats, capacity, levels, measure, pool
from qwen_hotword.hotwords.anchor_index import PhonemeAnchorIndex
from qwen_hotword.phonemes.coverage import load_phoneme_vocab
from qwen_hotword.phonemes.mfa_v03_assets import sha, write_json
from qwen_hotword.training.paired_labels import effective_workers
from qwen_hotword.training.stage_progress import stage_progress
from qwen_hotword.training.zh_en_common import read, rows, save_rows
from qwen_hotword.training.zh_en_foundation import verify_assets
from qwen_hotword.training.zh_en_labels import install_frontend, make_worker


def prepare(args: argparse.Namespace) -> None:
    cfg = read(ROOT / "configs/zh_en_noise70_dual.workzone.json")
    if args.mfa_env:
        cfg["mfa_environment"] = args.mfa_env
    base = ROOT / "outputs"
    base.mkdir(exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="zh_en_mfa_cpu_", dir=base))
    print("输出目录", out, flush=True)
    foundation = read(ROOT / cfg["foundation_config"])
    assets = verify_assets(ROOT, foundation)
    for spec in cfg["frontend_packages"]:
        for previous in (
            ROOT / cfg["output"],
            ROOT / cfg["source_run"],
            *base.glob("zh_en_mfa_cpu_*"),
        ):
            archive = previous / "frontend_runtime" / spec["filename"]
            if archive.is_file() and sha(archive) == spec["sha256"]:
                (out / "frontend_runtime").mkdir(exist_ok=True)
                shutil.copyfile(archive, out / "frontend_runtime" / archive.name)
                break
    install_frontend(out, cfg["frontend_packages"])
    _, _, prefix = make_worker(ROOT, out, foundation, cfg)
    items = bench.workload(ROOT, cfg)
    if args.quick:
        items = [
            item
            for group in sorted({w.group for w in items})
            for item in [w for w in items if w.group == group][:2]
        ]
    save_rows(out / "terms.jsonl", (i._asdict() for i in items))
    write_json(
        out / "plan.json",
        dict(
            assets=assets,
            vocab_sha256=foundation["vocab_sha256"],
            input_sha256=sha(out / "terms.jsonl"),
            sources=dict(Counter(i.source for i in items)),
            max_workers=effective_workers(min(args.max_workers, 2 if args.quick else 64)),
            seconds=1 if args.quick else args.seconds,
            quick=args.quick,
            p95_ms=args.p95_ms,
            success=args.success,
        ),
    )
    env = dict(
        os.environ,
        PYTHONPATH=str(out / "frontend_runtime"),
        CUDA_VISIBLE_DEVICES="",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
        MFA_ROOT_DIR=str(out / "mfa_main"),
        PYTHONWARNINGS="ignore::SyntaxWarning",
    )
    subprocess.run(
        [*prefix, "-u", str(Path(__file__).resolve()), "--run-dir", str(out)],
        check=True,
        env=env,
        cwd=ROOT,
    )


def cold(out: Path, item: bench.Term) -> None:
    # New interpreter + original checked file-based worker. The parent times process exit too.
    write_json(out / "cold_result.json", bench.reference(out, [item])[0])


def publication(out: Path, items: list[bench.Term], vocab: Any) -> list[dict[str, Any]]:
    # Each add uses a private copy of the original 2696 table, with one extra new entry.
    table = next(
        (
            p
            for p in (ROOT / "outputs").glob("zh_en_ascend2696_*/joint2696.jsonl")
            if sha(p) == "6cea94564cccea4c5f512e1d729e4d3a5a3e5241ebf33743fdf9db3604c1ff05"
        ),
        ROOT / "configs/zh_en_joint2351.v1.jsonl",
    )
    baseline = list(rows(table))
    keys = {r["surface"].casefold() for r in baseline}
    results = []
    for lang in ("zh", "us", "uk"):
        item = next(w for w in items if w.lang == lang and w.surface.casefold() not in keys)
        kit = out / f"cold_{lang}"
        kit.mkdir()
        for name in ("g2p_worker_config.json", "g2p_assets"):
            (kit / name).symlink_to(out / name)
        (kit / BASE).parent.mkdir()
        shutil.copyfile(table, kit / BASE)
        write_json(kit / "manifest.json", {"files": {BASE: sha(table)}})
        write_json(kit / "term.json", item._asdict())
        with (kit / "process.log").open("w") as log:
            start = time.perf_counter()
            subprocess.run(
                [sys.executable, "-u", "-B", str(Path(__file__).resolve()), "--cold", str(kit)],
                check=True,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            end = time.perf_counter()
        ids = read(kit / "cold_result.json")
        if not ids:
            raise ValueError(f"cold conversion failed for {item.surface}: {kit}")
        language = "zh" if lang == "zh" else "en"
        st = Store(kit)
        version = st.change(
            "add",
            language,
            item.surface,
            dict(
                token_ids=ids,
                phoneme_tokens=[vocab.tokens[i] for i in ids],
                languages=[language],
                sources=["benchmark"],
            ),
        )
        published = time.perf_counter()
        entries, _ = registry(st.path(st.version()), vocab)
        index = PhonemeAnchorIndex(entries)
        rebuilt = time.perf_counter()
        if version == st.base_id or index.entry_count != 1 + sum(
            len(r["pronunciations"]) for r in baseline
        ):
            raise ValueError("new index does not contain the added pronunciation")
        results.append(
            dict(
                language=lang,
                surface=item.surface,
                base_words=len(baseline),
                token_ids=ids,
                cold_ms=(end - start) * 1000,
                publish_ms=(published - end) * 1000,
                index_ms=(rebuilt - published) * 1000,
                total_ms=(rebuilt - start) * 1000,
            )
        )
    return results


def batches(
    out: Path,
    executor: ProcessPoolExecutor,
    pids: list[int],
    items: list[bench.Term],
    expected: list[tuple[int, ...] | None],
    vocab: Any,
) -> list[dict[str, Any]]:
    result = []
    sizes = sorted({len(items), *(n for n in bench.BATCHES if n <= len(items))})
    for size in sizes:
        with stage_progress(
            f"Convert and build index for {size} terms", total=size, every=100
        ) as tick:
            monitor = Monitor(pids)
            monitor.start()
            start = time.perf_counter()
            completed = {}
            try:
                tasks = {
                    executor.submit(bench.convert, item): i for i, item in enumerate(items[:size])
                }
                for task in as_completed(tasks):
                    completed[tasks[task]] = task.result()
                    tick(len(completed))
                converted = time.perf_counter()
                data = []
                errors = []
                mismatches = 0
                for i, item in enumerate(items[:size]):
                    ids, error = completed[i].ids, completed[i].error
                    mismatches += int(expected[i] is not None and expected[i] != ids)
                    if not ids:
                        errors.append(dict(surface=item.surface, reason=error))
                        continue
                    data.append(
                        dict(
                            surface=item.surface,
                            pronunciations=[
                                dict(
                                    token_ids=ids,
                                    phoneme_tokens=[vocab.tokens[t] for t in ids],
                                    languages=[item.lang],
                                    sources=[item.source],
                                )
                            ],
                        )
                    )
                path = out / f"batch_{size}.jsonl"
                save_rows(path, data)
                written = time.perf_counter()
                if data:
                    entries, _ = registry(path, vocab)
                    index = PhonemeAnchorIndex(entries)
                    if index.entry_count != len(data):
                        raise ValueError("index size mismatch")
                end = time.perf_counter()
            finally:
                resources = monitor.finish(time.perf_counter() - start)
        elapsed = converted - start
        result.append(
            dict(
                requests=size,
                successful=len(data),
                units=sum(v.units for v in completed.values()),
                mean_g2p_ms=sum(v.rewrite_seconds for v in completed.values()) * 1000 / len(data)
                if data
                else None,
                success_rate=len(data) / size,
                seconds=elapsed,
                words_s=len(data) / elapsed,
                amortized_ms=1000 * elapsed / size,
                write_ms=1000 * (written - converted),
                index_ms=1000 * (end - written),
                total_ms=1000 * (end - start),
                mismatches=mismatches,
                failures=errors,
                **resources,
            )
        )
        if size == len(items):
            for i in range(size):
                expected[i] = completed[i].ids
    return result


def run(out: Path) -> None:
    from qwen_hotword.evaluation.mfa_report import export

    plan = read(out / "plan.json")
    items = [bench.Term(**r) for r in rows(out / "terms.jsonl")]
    vocab = load_phoneme_vocab(read(out / "g2p_worker_config.json")["vocab"])
    report: dict[str, Any] = dict(
        plan=plan,
        runtime=read(out / "logs/runtime_probe.json"),
        machine=platform.machine(),
        cpu_model=next(
            (
                line.split(":", 1)[1].strip()
                for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name") and ":" in line
            ),
            platform.machine(),
        )
        if Path("/proc/cpuinfo").exists()
        else platform.processor(),
        system=platform.system(),
        gpu_used=False,
        cpu_affinity=len(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else os.cpu_count(),
        calibration=[],
        concurrency=[],
        groups=[],
        status="running",
    )

    def checkpoint() -> None:
        write_json(out / "report.json", report)

    with stage_progress("Fresh processes, private publication and next-sentence index"):
        probes = [
            bench.term("星澜阅读灯", "cold"),
            bench.term("Maple Beacon", "cold"),
            bench.term("Maple Beacon", "cold", "uk"),
        ]
        report["cold"] = publication(out, probes, vocab)
    groups = defaultdict(list)
    for i, item in enumerate(items):
        groups[item.group].append(i)
    sample = sorted(i for group in groups.values() for i in group[:5])
    with stage_progress("Check original MFA Top1 responses on a stratified sample"):
        original = bench.reference(out, [items[i] for i in sample])
    expected: list[tuple[int, ...] | None] = [None] * len(items)
    for i, ids in zip(sample, original, strict=True):
        expected[i] = ids
    report["reference_checked"] = len(sample)
    checkpoint()
    for n in levels(plan["max_workers"]):
        with pool(out, n) as (executor, pids):
            if n == 1:
                for probe, record in zip(probes, report["cold"], strict=True):
                    start = time.perf_counter()
                    response = executor.submit(bench.convert, probe).result()
                    record["warm_ms"] = (time.perf_counter() - start) * 1000
                    if list(response.ids) != record["token_ids"]:
                        raise ValueError(f"cold/warm pronunciation mismatch: {probe.surface}")
                with stage_progress(
                    "Single worker, one outstanding request per language/length group",
                    total=len(groups),
                    every=1,
                ) as tick:
                    for group, indices in sorted(groups.items()):
                        stats = Stats()
                        for i in indices[:50]:
                            start = time.perf_counter()
                            result = executor.submit(bench.convert, items[i]).result()
                            stats.add(time.perf_counter() - start, result, expected[i])
                        report["groups"].append(dict(group=group, **stats.summary(stats.elapsed)))
                        tick(len(report["groups"]))
            row = measure(executor, pids, items, expected, n, min(5, plan["seconds"]))
            report["calibration"].append(row)
            print("Worker sweep", row, flush=True)
            checkpoint()
    best = max(report["calibration"], key=lambda r: r["words_s"])["workers"]
    report["chosen_workers"] = best
    with pool(out, best) as (executor, pids):
        report["batches"] = batches(out, executor, pids, items, expected, vocab)
        checkpoint()
        for c in levels(4 if plan["quick"] else 128):
            row = measure(executor, pids, items, expected, c, plan["seconds"])
            report["concurrency"].append(row)
            print("Concurrency sweep", row, flush=True)
            checkpoint()
    report["capacity"] = capacity(report["concurrency"], plan["p95_ms"], plan["success"])
    report["mismatches"] = sum(
        r["mismatches"]
        for k in ("groups", "calibration", "batches", "concurrency")
        for r in report[k]
    )
    report["status"] = "completed" if not report["mismatches"] else "output_difference"
    checkpoint()
    export(out, report)
    peak = report["capacity"]["peak"]
    print(
        f"峰值 {peak['words_s']:.2f} 个成功词/秒，"
        f"最高达标并发档 {report['capacity']['highest_passing'] or '无'}，"
        f"输出差异 {report['mismatches']} 次",
        flush=True,
    )
    print("可直接查看", out / "summary.html", flush=True)
    print("结果目录", out, "\n请回传", out / "return_bundle.zip", flush=True)
    if report["mismatches"]:
        raise SystemExit("MFA output differences detected; inspect report")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--max-workers", type=int, default=64, choices=range(1, 65), metavar="1..64")
    p.add_argument(
        "--seconds", type=int, default=60, help="request submission time per concurrency level"
    )
    p.add_argument("--mfa-env", help="existing MFA Conda environment (default aligner)")
    p.add_argument("--p95-ms", type=float, default=100)
    p.add_argument("--success", type=float, default=0.999)
    p.add_argument("--quick", action="store_true", help="14-term check only, no capacity claim")
    p.add_argument("--run-dir", type=Path, help=argparse.SUPPRESS)
    p.add_argument("--cold", type=Path, help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.seconds < 1 or not 0 < a.success <= 1 or not 0 < a.p95_ms < float("inf"):
        p.error("positive seconds, finite positive P95 and success in (0,1] required")
    if a.cold:
        cold(a.cold, bench.Term(**read(a.cold / "term.json")))
    elif a.run_dir:
        run(a.run_dir)
    else:
        prepare(a)


if __name__ == "__main__":
    main()
