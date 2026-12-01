"""Content-addressed bilingual tables. Writers serialize and publish CURRENT last."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any

BASE = "assets/joint2696.jsonl"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def norm(word: str) -> str:
    return " ".join(word.casefold().split())


def atomic(path: Path, data: bytes) -> None:
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        try:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
            os.replace(f.name, path)
        finally:
            Path(f.name).unlink(missing_ok=True)


class Store:
    def __init__(self, kit: Path):
        self.kit = kit
        self.base = kit / BASE
        self.base_id: str = json.loads((kit / "manifest.json").read_text())["files"][BASE]
        if sha(self.base) != self.base_id:
            raise ValueError("original table hash mismatch")
        self.folder = kit / "hotword_state" / self.base_id
        self.folder.mkdir(exist_ok=True, parents=True)
        self.pointer = self.folder / "CURRENT"

    def version(self) -> str:
        try:
            v: str = self.pointer.read_text().strip()
        except FileNotFoundError:
            return self.base_id
        if not re.fullmatch("[0-9a-f]{64}", v):
            raise ValueError("invalid CURRENT")
        return v

    def path(self, v: str) -> Path:
        p = self.base if v == self.base_id else self.folder / (v + ".jsonl")
        if sha(p) != v:
            raise ValueError("word table checksum mismatch")
        return p

    def change(self, action: str, lang: str, word: str, pronunciation: Any = None) -> str:
        if lang not in {"zh", "en"} or action not in {"add", "remove"} or not norm(word):
            raise ValueError("invalid action, language or word")
        with (self.folder / "lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            old = self.version()
            rows = [json.loads(x) for x in self.path(old).read_text().splitlines() if x]
            row = next((r for r in rows if norm(r["surface"]) == norm(word)), None)
            if action == "add":
                if row is None:
                    row = {"surface": word.strip(), "pronunciations": []}
                    rows.append(row)
                same = next(
                    (
                        p
                        for p in row["pronunciations"]
                        if p["token_ids"] == pronunciation["token_ids"]
                    ),
                    None,
                )
                if same is None:
                    row["pronunciations"].append(pronunciation)
                elif lang in same["languages"]:
                    return old
                else:
                    same["languages"].append(lang)
            else:
                if row is None or not any(lang in p["languages"] for p in row["pronunciations"]):
                    return old
                keep = []
                for p in row["pronunciations"]:
                    if lang in p["languages"]:
                        # us in the legacy zh+us rows denotes embedded US G2P, not EN ownership.
                        p["languages"] = [
                            x
                            for x in p["languages"]
                            if x != lang and not (lang == "zh" and x == "us")
                        ]
                    if p["languages"]:
                        keep.append(p)
                row["pronunciations"] = keep
                if not keep:
                    rows.remove(row)
            if not rows:
                raise ValueError("keep at least one surface; no change published")
            data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()
            new = hashlib.sha256(data).hexdigest()
            atomic(self.folder / (new + ".jsonl"), data)
            atomic(self.pointer, (new + "\n").encode())
            return new
