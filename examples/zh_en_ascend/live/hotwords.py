"""CLI for local MFA add / language-specific delete; runs on CPU."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path
from typing import Any

from store import Store, norm

HERE = Path(__file__).resolve().parent
KIT = HERE.parent
sys.path.insert(0, str(HERE / "src"))


def pronunciation(word: str, lang: str, accent: str) -> dict[str, Any]:
    from qwen_hotword.phonemes.mfa_v03_runtime import run
    from qwen_hotword.training.zh_en_labels import frontend

    cfg = json.loads((HERE / "mfa_config.json").read_text())
    for pkg, expected in cfg["frontend"].items():
        if version(pkg) != expected:
            raise ValueError(f"expected {pkg}=={expected}")
    units = frontend(word, "zh" if lang == "zh" else accent)
    with tempfile.TemporaryDirectory() as tmp:
        req, out = Path(tmp) / "req.jsonl", Path(tmp) / "pred.jsonl"
        req.write_text(
            "".join(
                json.dumps({"language": g, "word": w}) + "\n"
                for g, w in dict.fromkeys((u["language"], u["word"]) for u in units)
            )
        )
        run(cfg, HERE / "mfa", KIT, req, out)
        lookup = {
            (p["language"], p["word"]): p for p in map(json.loads, out.read_text().splitlines())
        }
    tokens = json.loads((KIT / cfg["vocab"]).read_text())["tokens"]
    ids: list[int] = []
    for u in units:
        p = lookup[u["language"], u["word"]]
        if p["status"] != "ok" or not p["candidates"][0]["usable"]:
            raise ValueError(f"MFA failed: {u['word']} ({p['status']}); try --spoken")
        ids.extend(p["candidates"][0]["token_ids"])
    if not ids or any(type(i) is not int or not 2 <= i < len(tokens) for i in ids):
        raise ValueError("invalid MFA IDs")
    return dict(
        languages=[lang],
        sources=["local_mfa_" + ("zh" if lang == "zh" else accent)],
        token_ids=ids,
        phoneme_tokens=[tokens[i] for i in ids],
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    cmd = ap.add_subparsers(dest="action", required=True)
    for action in ("add", "remove", "show", "status"):
        arg = cmd.add_parser(action)
        if action != "status":
            arg.add_argument("word")
        if action in ("add", "remove"):
            arg.add_argument("--lang", choices=["en", "zh"], required=True)
        if action == "add":
            arg.add_argument("--accent", choices=["us", "uk"], default="us")
            arg.add_argument("--spoken", help="explicit spoken form for digits/acronyms")
    a = ap.parse_args()
    st = Store(KIT)
    if a.action in ("add", "remove"):
        p = pronunciation(a.spoken or a.word, a.lang, a.accent) if a.action == "add" else None
        v = st.change(a.action, a.lang, a.word, p)
    else:
        v = st.version()
    rows = [json.loads(x) for x in st.path(v).read_text().splitlines()]
    print(
        json.dumps(
            dict(
                table_sha256=v,
                surfaces=len(rows),
                matches=[r for r in rows if norm(r["surface"]) == norm(getattr(a, "word", ""))],
            ),
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
