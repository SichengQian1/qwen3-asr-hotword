"""Persistent inference: submit one WAV per stdin JSON line; pin one table per utterance."""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Any

from store import Store, sha

HERE = Path(__file__).resolve().parent
KIT = HERE.parent
sys.path.insert(0, str(KIT))


class LiveIndex:
    def __init__(self, store: Store, base_state: Any, build: Any):
        self.store, self.active, self.build = store, base_state, build
        self.version = store.base_id

    def begin_sentence(self) -> tuple[str, Any]:
        try:
            new = self.store.version()
            if new != self.version:
                replacement = self.build(self.store.path(new))
                self.version, self.active = new, replacement
        except (ValueError, KeyError, OSError, TypeError, RuntimeError) as exc:
            print(f"Reload failed; retaining {self.version}: {exc}", file=sys.stderr, flush=True)
        return self.version, self.active


def main() -> None:
    import run_ascend as rt
    import torch

    from qwen_hotword.hotwords.anchor_index import PhonemeAnchorIndex

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--backend", choices=["npu", "cuda"], default="npu")
    ap.add_argument("--dtype", choices=["bfloat16", "float16"], default="bfloat16")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    meta = json.loads((KIT / "manifest.json").read_text())
    for folder, items in ((KIT, meta["files"]), (a.model, meta["base_model_files"])):
        for name, h in items.items():
            rt.pin(folder / name, h)
    cfg = json.loads((HERE / "mfa_config.json").read_text())
    rt.pin(KIT / "assets/vocab.json", cfg["vocab_sha256"])
    rt.pin(KIT / "assets/head.pt", cfg["head_sha256"])
    if rt.metadata.version("transformers") != "4.57.6":
        raise ValueError("expected transformers 4.57.6")
    if a.backend == "npu":
        import torch_npu  # noqa: F401

        rt.ext._sync_cuda = lambda torch, device: torch.npu.synchronize(device)
    accel = getattr(torch, a.backend)
    if not accel.is_available() or accel.device_count() != 1:
        raise ValueError("expose exactly one allocated accelerator")
    accel.set_device(0)
    st = Store(KIT)
    vocab = rt.load_phoneme_vocab(KIT / "assets/vocab.json")
    entries, owners = rt.common.registry(st.base, vocab)
    device = a.backend + ":0"
    d = rt.detector(a.model, vocab, entries, device, getattr(torch, a.dtype))

    def build(path: Path) -> Any:
        es, os_ = rt.common.registry(path, vocab)
        nd = copy.copy(
            d
        )  # share the already-loaded tower and head, replace CPU lookup objects only
        nd.hotword_by_id = {e.hotword_id: e for e in es}
        nd.anchor_index = PhonemeAnchorIndex(es, config=rt.AnchorIndexConfig())
        return nd, es, os_

    state = LiveIndex(st, (d, entries, owners), build)
    a.out.mkdir(parents=True, exist_ok=True)
    session = uuid.uuid4().hex
    print(f"READY pid={os.getpid()} one JSON request per line; Ctrl-D to quit", flush=True)
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            uid = row["sample_id"]
            if not isinstance(uid, str) or not uid or uid in (".", "..") or Path(uid).name != uid:
                raise ValueError("sample_id must be a single filename component")
            output = a.out / (uid + ".zip")
            receipt = output.with_suffix(".zip.run.json")
            if output.exists() or receipt.exists():
                raise ValueError("duplicate output; choose a fresh sample_id")
            row["audio_path"] = str(Path(row["audio_path"]).resolve(strict=True))
            with tempfile.TemporaryDirectory() as tmp:
                manifest = Path(tmp) / "input"
                manifest.write_text(json.dumps(row))
                samples = rt.common.sample_rows(manifest)
            v, (current, es, os_) = state.begin_sentence()
            rt.common.deliver(samples, current, vocab, es, os_, output)
            info = dict(
                session=session,
                pid=os.getpid(),
                sample_id=uid,
                table_sha256=v,
                surfaces=len({e.surface for e in es}),
                kit_sha256=sha(KIT / "manifest.json"),
                delivery_sha256=sha(output),
                backend=a.backend,
                dtype=a.dtype,
                attention="eager",
            )
            rt.write_json(receipt, info)
            print(json.dumps(info), flush=True)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            print(f"Request failed: {exc}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
