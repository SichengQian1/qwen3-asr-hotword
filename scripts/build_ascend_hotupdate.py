"""Build a relocatable companion ZIP for the already-delivered epoch25 Ascend kit."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from package_zh_en_rag_kit import runtime_sources

from qwen_hotword.phonemes.mfa_v03_assets import pin, sha


def build(output: Path) -> None:
    src = ROOT / "src"
    live = ROOT / "examples/zh_en_ascend/live"
    f = json.loads((ROOT / "configs/zh_en_foundation.workzone.json").read_text())
    ck = json.loads((ROOT / "configs/aishell_original_retrieval.workzone.json").read_text())
    files = {p.name: p for p in live.iterdir() if p.suffix in {".py", ".md"}}
    for p in runtime_sources(live / "hotwords.py", src):
        files["src/" + p.relative_to(src).as_posix()] = p
    models = {}
    for lang, s in f["models"].items():
        d = ROOT / s["directory"]
        modeldir = "g2p/" + s["name"] + "/"
        spec = {}
        for n, h in s["files_sha256"].items():
            pin(d / n, h)
            files["mfa/" + lang + "/" + modeldir + n] = d / n
            spec[modeldir + n] = {"sha256": h}
        files["mfa/" + lang + "/LICENSE"] = d.parent.parent / "LICENSE"
        models[lang] = dict(
            repo=s["repo"],
            revision=s["revision"],
            dialect=s["name"],
            symbol_suffix="txt",
            files=spec,
        )
    config = dict(
        models=models,
        vocab="assets/vocab.json",
        vocab_sha256=f["vocab_sha256"],
        head_sha256=ck["required_checkpoint_sha256"],
        g2p_num_pronunciations=1,
        frontend={"pypinyin": "0.55.0", "jieba": "0.42.1"},
        environment={"allowed_mfa_versions": ["3.4.0", "3.4.3"]},
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        pending = Path(tmp) / "live.zip"
        with zipfile.ZipFile(pending, "w", zipfile.ZIP_DEFLATED) as z:
            for n, p in sorted(files.items()):
                z.write(p, "live/" + n)
            z.writestr("live/mfa_config.json", json.dumps(config, indent=2))
        with zipfile.ZipFile(pending) as z:
            if z.testzip():
                raise ValueError("bad ZIP")
        os.link(pending, output)
    print(f"{output.resolve()} SHA256 {sha(output)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, required=True)
    build(ap.parse_args().output)
