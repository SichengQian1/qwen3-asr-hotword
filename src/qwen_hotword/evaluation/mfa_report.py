"""Export a standalone Chinese benchmark brief and machine-readable measurements."""

from __future__ import annotations

import csv
import html
import zipfile
from pathlib import Path
from typing import Any

GROUPS = dict(
    zh_short="中文 1–2 字",
    zh_medium="中文 3–5 字",
    zh_long="中文 6 字及以上",
    us="美式单词",
    uk="英式单词",
    en_phrase="英文短语",
    zh_en="中英混合",
)
LABELS = dict(
    workers="进程数",
    concurrency="并发",
    requests="请求词数",
    successful="成功词数",
    words_s="成功词/秒",
    mean_ms="平均 ms",
    p95_ms="P95 ms",
    cpu_cores="CPU 核",
    peak_rss_mib="峰值 RSS MiB",
    success_rate="成功率",
    seconds="转换秒数",
    amortized_ms="摊销 ms/词",
    write_ms="写表 ms",
    index_ms="建索引 ms",
    total_ms="总计 ms",
    surface="热词",
    language="模型",
    base_words="底表词数",
    cold_ms="冷转换 ms",
    warm_ms="常驻转换 ms",
    publish_ms="发布 ms",
    group="分组",
    units="成功词的转换单元",
    mean_g2p_ms="纯 G2P ms/成功词",
    mismatches="输出差异",
)
ONLINE = (
    "workers concurrency requests successful words_s mean_ms mean_g2p_ms p95_ms "
    "cpu_cores peak_rss_mib success_rate mismatches"
)
TABLES = {
    "concurrency": ("固定进程数下的并发性能", ONLINE),
    "batches": (
        "独立批量制表",
        "requests successful seconds words_s mean_g2p_ms amortized_ms write_ms index_ms "
        "total_ms cpu_cores peak_rss_mib success_rate mismatches",
    ),
    "groups": (
        "单进程分组抽测",
        "group requests successful units mean_ms mean_g2p_ms p95_ms words_s "
        "success_rate mismatches",
    ),
    "cold": (
        "单次进程冷启动及加词",
        "language surface base_words cold_ms warm_ms publish_ms index_ms total_ms",
    ),
    "calibration": (
        "并行度试跑",
        ONLINE,
    ),
}


def chart(data: list[dict[str, Any]], x: str, y: str, title: str) -> str:
    maximum = max([float(r[y]) for r in data] + [0.001]) * 1.15
    points = []
    labels = []
    for i, row in enumerate(data):
        px = 35 + 460 * i / max(1, len(data) - 1)
        py = 170 - 152 * row[y] / maximum
        points.append(f"{px:.1f},{py:.1f}")
        labels.append(
            f'<circle cx="{px}" cy="{py}" r="4" fill="#a52035"/>'
            f'<text x="{px}" y="{py - 10}">{row[y]:.1f}</text>'
            f'<text x="{px}" y="191">{row[x]}</text>'
        )
    return (
        f'<section><b>{title}</b><svg viewBox="0 0 530 205" role="img" aria-label="{title}">'
        '<path d="M25 170 H505" stroke="#c7ced9"/>'
        f'<polyline points="{" ".join(points)}" fill="none" stroke="#a52035" stroke-width="2"/>'
        + "".join(labels)
        + f"</svg>{LABELS[x]}（各档等距）</section>"
    )


def display(key: str, value: Any) -> str:
    if value is None:
        return "—"
    if key == "group":
        return GROUPS[value]
    if key == "success_rate":
        return f"{value:.3%}"
    return f"{value:.3f}" if isinstance(value, float) else html.escape(str(value))


def export(out: Path, report: dict[str, Any]) -> None:
    plan = report["plan"]
    cap = report["capacity"]
    highest = cap["highest_passing"]
    peak = cap["peak"]
    title = "中英热词 MFA 性能测试"
    if plan["quick"] or report["mismatches"]:
        title += "（流程检查或输出差异，勿用于容量结论）"
    page = [
        """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<title>中英热词 MFA 性能</title><style>
body{font:15px/1.7 system-ui,sans-serif;color:#1c2e42;margin:3% auto;width:96%;max-width:1320px}
h1,h2,b{color:#992037}h2{margin:24px 0 8px}table{border-collapse:collapse;width:100%}
td,th{padding:6px;text-align:right;white-space:nowrap;border-bottom:1px solid #ddd}
th{background:#eff3f8}div{overflow:auto}section{width:49%;display:inline-block;text-align:center}
svg{display:block;width:100%}text{font:11px system-ui;text-anchor:middle;fill:#27394b}
@media print{section,table,h2{break-inside:avoid}td,th{font-size:10px;padding:2px}}
</style>""",
        f"<h1>{title}</h1>",
        f"<p>{report['system']} / {report['machine']} · MFA {report['runtime']['mfa_version']}"
        f" · {report['chosen_workers']} 个常驻进程 · 每档提交 {plan['seconds']} 秒"
        f" · 抽查原版 {report['reference_checked']} 词 · 输出差异 {report['mismatches']} 次</p>",
        f"<p>{html.escape(report['cpu_model'])} · 去重后输入"
        f" {sum(plan['sources'].values())} 词</p>",
        f"<p>峰值 {peak['words_s']:.2f} 个成功词/秒，出现在 {peak['concurrency']} 并发。"
        f"在 P95 ≤ {plan['p95_ms']} ms、成功率 ≥ {plan['success']:.2%} 且输出一致的条件下，"
        f"本次达标的最高测试档为 {highest if highest else '无'}。</p>",
        chart(report["concurrency"], "concurrency", "words_s", "有效吞吐量（词/秒）"),
        chart(report["concurrency"], "concurrency", "p95_ms", "请求 P95（毫秒）"),
        chart(report["batches"], "requests", "total_ms", "建库总耗时（毫秒）"),
        chart(report["calibration"], "workers", "words_s", "进程扩展性（词/秒）"),
    ]
    for key, (heading, columns) in TABLES.items():
        fields = columns.split()
        page.append(
            f"<h2>{heading}</h2><div><table><tr>"
            + "".join(f"<th>{LABELS[k]}</th>" for k in fields)
            + "</tr>"
        )
        with (out / f"{key}.csv").open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([LABELS[k] for k in fields])
            for r in report[key]:
                writer.writerow(
                    [display(k, r[k]) if k in ("group", "success_rate") else r[k] for k in fields]
                )
                page.append(
                    "<tr>" + "".join(f"<td>{display(k, r[k])}</td>" for k in fields) + "</tr>"
                )
        page.append("</table></div>")
    page.append("""<p>每次请求一个完整热词，包含排队、进程通信、文本前端、MFA 和 183 类映射。
    纯 G2P 取每个成功词内部官方重写函数调用的时间总和，再对成功词求平均。
    并发阶段循环使用词面，每次重算发音。成功率表示得到了有效音素序列，未听审发音。
    冷转换含 Python 启动和文件校验，常驻转换为同词预热后单次请求，总计采用冷转换。
    加词按单写入者计时，另计立即重建索引，未计等待下一句话。
    批量计时覆盖从空表建库，失败输入仅计入分母。CPU 核为总 CPU 时间除以墙钟时间，
    RSS 为每 100 ms 采样的主进程及工作进程之和，共享页面可能重复计入。</p></html>""")
    (out / "summary.html").write_text("".join(page), encoding="utf8")
    with zipfile.ZipFile(out / "return_bundle.zip", "x", zipfile.ZIP_DEFLATED) as z:
        for name in ["report.json", "summary.html", *(f"{k}.csv" for k in TABLES)]:
            z.write(out / name, name)
