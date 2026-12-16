"""Closed-loop, single-hotword CPU workload. The clock includes queueing and IPC."""

from __future__ import annotations

import math
import multiprocessing
import os
import sys
import threading
import time
from collections import Counter
from collections.abc import Iterator
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from qwen_hotword.evaluation.mfa_benchmark import Conversion, Term, convert, prepare_worker, ready
from qwen_hotword.training.stage_progress import stage_progress


def usage(pids: list[int]) -> tuple[float, float]:
    """Aggregate parent + resident workers. RSS intentionally counts shared pages per process."""
    if sys.platform == "linux":
        ticks = pages = 0
        for pid in pids:
            fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
            ticks += int(fields[11]) + int(fields[12])
            pages += int(fields[21])
        return ticks / os.sysconf("SC_CLK_TCK"), pages * os.sysconf("SC_PAGE_SIZE") / 2**20
    import psutil  # type: ignore[import-untyped]

    procs = [psutil.Process(p) for p in pids]
    return sum(sum(p.cpu_times()[:2]) for p in procs), sum(
        p.memory_info().rss for p in procs
    ) / 2**20


class Monitor:
    def __init__(self, pids: list[int]):
        self.pids = pids
        self.peak = 0.0
        self.done = threading.Event()
        self.thread = threading.Thread(target=self.poll, daemon=True)

    def poll(self) -> None:
        while not self.done.wait(0.1):
            self.peak = max(self.peak, usage(self.pids)[1])

    def start(self) -> None:
        self.cpu, self.peak = usage(self.pids)
        self.thread.start()

    def finish(self, seconds: float) -> dict[str, float]:
        self.done.set()
        self.thread.join()
        cpu, rss = usage(self.pids)
        return dict(cpu_cores=(cpu - self.cpu) / seconds, peak_rss_mib=max(rss, self.peak))


@contextmanager
def pool(directory: Path, n: int) -> Iterator[tuple[ProcessPoolExecutor, list[int]]]:
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(
        n, mp_context=ctx, initializer=prepare_worker, initargs=(directory, ctx.Barrier(n))
    ) as executor:
        with stage_progress(f"Load and warm {n} CPU workers", total=n, every=8) as tick:
            tasks = [executor.submit(ready) for _ in range(n)]
            pids = []
            for future in tasks:
                pids.append(future.result())
                tick(len(pids))
            if len(set(pids)) != n:
                raise RuntimeError("worker warmup incomplete")
        yield executor, [os.getpid(), *pids]


class Stats:
    def __init__(self) -> None:
        self.hist: Counter[int] = Counter()
        self.failures: Counter[str] = Counter()
        self.mismatch = 0
        self.success = 0
        self.elapsed = 0.0
        self.units = 0
        self.rewrite_seconds = 0.0

    def add(self, latency: float, result: Conversion, expected: tuple[int, ...] | None) -> None:
        self.hist[round(latency * 1e6)] += 1
        self.elapsed += latency
        self.mismatch += int(expected is not None and result.ids != expected)
        if result.ids:
            self.success += 1
            self.units += result.units
            self.rewrite_seconds += result.rewrite_seconds
        else:
            self.failures[result.error or "empty"] += 1

    def summary(self, seconds: float) -> dict[str, Any]:
        total = self.hist.total()
        position = math.ceil(total * 0.95)
        for us in sorted(self.hist):
            position -= self.hist[us]
            if position <= 0:
                break
        return dict(
            requests=total,
            units=self.units,
            mean_g2p_ms=self.rewrite_seconds * 1000 / self.success if self.success else None,
            successful=self.success,
            success_rate=self.success / total,
            seconds=seconds,
            words_s=self.success / seconds,
            mean_ms=self.elapsed * 1000 / total,
            p95_ms=us / 1000,
            mismatches=self.mismatch,
            failures=dict(self.failures),
        )


def measure(
    executor: ProcessPoolExecutor,
    pids: list[int],
    items: list[Term],
    expected: list[tuple[int, ...] | None],
    concurrency: int,
    seconds: float,
) -> dict[str, Any]:
    stats = Stats()
    pending: dict[Future[Conversion], tuple[float, int]] = {}
    sent = 0
    monitor = Monitor(pids)
    with stage_progress(
        f"{len(pids) - 1} workers / {concurrency} in flight / {seconds:g}s"
    ) as tick:
        monitor.start()
        start = time.perf_counter()
        deadline = start + seconds
        try:
            while True:
                while len(pending) < concurrency and time.perf_counter() < deadline:
                    index = sent % len(items)
                    begin = time.perf_counter()
                    pending[executor.submit(convert, items[index])] = (begin, index)
                    sent += 1
                if not pending:
                    break
                finished, _ = wait(pending, return_when=FIRST_COMPLETED)
                now = time.perf_counter()
                for task in finished:
                    begin, index = pending.pop(task)
                    stats.add(now - begin, task.result(), expected[index])
                tick(sent - len(pending))
        finally:
            duration = time.perf_counter() - start
            resources = monitor.finish(duration)
    return dict(
        workers=len(pids) - 1, concurrency=concurrency, **stats.summary(duration), **resources
    )


def levels(maximum: int) -> list[int]:
    return sorted({maximum, *(2**i for i in range(maximum.bit_length()))})


def capacity(results: list[dict[str, Any]], p95_ms: float, success: float) -> dict[str, Any]:
    passing = [
        r
        for r in results
        if r["p95_ms"] <= p95_ms and r["success_rate"] >= success and not r["mismatches"]
    ]
    return dict(
        peak=max(results, key=lambda r: r["words_s"]),
        p95_limit_ms=p95_ms,
        min_success=success,
        highest_passing=max((r["concurrency"] for r in passing), default=None),
    )
