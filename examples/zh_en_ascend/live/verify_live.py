"""Show index-switch evidence and acoustic outcome separately for one repeated WAV."""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path
from typing import Any

from store import norm, sha


def inspect(path: Path, word: str) -> dict[str, Any]:
    r = json.loads(path.with_suffix(".zip.run.json").read_text())
    if sha(path) != r["delivery_sha256"]:
        raise ValueError(f"delivery checksum mismatch: {path}")
    with zipfile.ZipFile(path) as z:
        ctx = json.loads(z.read("delivery/stream_contexts.json"))
        aud = json.loads(z.read("delivery/audio_manifest.json"))
    (key,) = aud
    (s,) = aud[key].values()
    hits = {}
    for mode, groups in ctx.items():
        hits[mode] = [
            i + 1
            for i, step in enumerate(groups[key][s["sample_id"]])
            if any(norm(c["word"]) == norm(word) for c in step)
        ]
    return {**r, "group": key, "wav_sha256": s["audio_sha256"], "hit_steps": hits}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("word")
    p.add_argument("zips", nargs=3, type=Path, metavar="ZIP")
    a = p.parse_args()
    before, added, removed = results = [inspect(path, a.word) for path in a.zips]
    print(json.dumps(results, ensure_ascii=False, indent=2))
    for k in ("pid", "session", "wav_sha256", "group", "kit_sha256", "backend", "dtype"):
        if len({r[k] for r in results}) != 1:
            raise SystemExit(f"not the same experiment: {k}")
    if (
        added["surfaces"] != before["surfaces"] + 1
        or removed["surfaces"] != before["surfaces"]
        or added["table_sha256"] in (before["table_sha256"], removed["table_sha256"])
    ):
        raise SystemExit("add/remove table transitions not observed")
    print("PASS: same process, same WAV, version changed on next sentence.")
    if any(before["hit_steps"].values()) or any(removed["hit_steps"].values()):
        raise SystemExit("unexpected hit before addition or after removal")
    if not added["hit_steps"]["RAG_top7_stream"]:
        raise SystemExit("Version switch passed; positive WAV did not pass acoustic Top7 gates.")
    print("PASS: target absent / present / absent in actual delivery.")


if __name__ == "__main__":
    main()
