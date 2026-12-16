from __future__ import annotations

import json
import sqlite3
import zipfile
from pathlib import Path
from typing import Any

from qwen_hotword.evaluation import mfa_benchmark as bench
from qwen_hotword.evaluation.mfa_load import Stats, capacity, levels
from qwen_hotword.evaluation.mfa_report import export


def test_maximum_batch_uses_unique_spellings_without_lookup(tmp_path: Path) -> None:
    with sqlite3.connect(tmp_path / "pronunciations.sqlite") as db:
        db.execute("CREATE TABLE words(lang TEXT, word TEXT)")
        db.executemany(
            "INSERT INTO words VALUES ('us',?)",
            [
                (f"sample{chr(i + 97)}{chr(j + 97)}{chr(k + 97)}",)
                for i in range(3)
                for j in range(26)
                for k in range(26)
            ],
        )
    words = bench.workload(Path(__file__).resolve().parents[1], {"source_run": str(tmp_path)})
    assert len(words) == len({w.surface.casefold() for w in words}) == max(bench.BATCHES) == 4000
    assert sum(w.source == "joint2696" for w in words) == 2696
    assert {w.group for w in words} == {
        "us",
        "uk",
        "zh_short",
        "zh_medium",
        "zh_long",
        "en_phrase",
        "zh_en",
    }
    assert next(w.spoken for w in words if w.surface == "芒果TV") == "芒果 tee vee"
    assert all(not any(c.isdigit() for c in w.spoken) for w in words)


def test_success_and_capacity_include_failed_requests() -> None:
    stats = Stats()
    for _ in range(19):
        stats.add(0.003, bench.Conversion((2,)), (2,))
    stats.add(0.25, bench.Conversion((), "invalid"), (3,))
    row = stats.summary(2)
    assert row["words_s"] == 9.5
    assert row["p95_ms"] == 3
    assert row["success_rate"] == 0.95
    assert row["mismatches"] == 1
    rows = [
        dict(row, concurrency=4),
        dict(row, concurrency=2, mismatches=0),
        dict(row, concurrency=8, mismatches=0, p95_ms=111),
    ]
    assert capacity(rows, 100, 0.95)["highest_passing"] == 2
    assert capacity(rows, 100, 0.999)["highest_passing"] is None
    assert levels(6) == [1, 2, 4, 6]


def test_export_contains_only_summary_files(tmp_path: Path) -> None:
    stats = Stats()
    stats.add(0.005, bench.Conversion((4,), units=1), (4,))
    row = dict(stats.summary(0.005), workers=1, concurrency=1, cpu_cores=0.5, peak_rss_mib=100)
    report: dict[str, Any] = dict(
        plan=dict(quick=True, sources={"test": 1}, seconds=1, p95_ms=100, success=0.999),
        runtime=dict(mfa_version="3.4.3"),
        machine="test",
        cpu_model="test",
        system="Linux",
        chosen_workers=1,
        reference_checked=1,
        mismatches=0,
        concurrency=[row],
        calibration=[row],
        capacity=capacity([row], 100, 0.999),
        groups=[dict(row, group="zh_short")],
        batches=[dict(row, amortized_ms=5, write_ms=1, index_ms=2, total_ms=8)],
        cold=[
            dict(
                language="zh",
                surface="测验",
                base_words=2351,
                cold_ms=100,
                warm_ms=5,
                publish_ms=5,
                index_ms=5,
                total_ms=110,
            )
        ],
    )
    (tmp_path / "report.json").write_text(json.dumps(report))
    export(tmp_path, report)
    with zipfile.ZipFile(tmp_path / "return_bundle.zip") as z:
        assert z.testzip() is None
        assert len(z.namelist()) == 7
        assert z.read("summary.html").count(b"<svg") == 4
        assert "峰值 RSS" in z.read("concurrency.csv").decode("utf-8-sig")
