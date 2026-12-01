from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from qwen_hotword.hotwords.anchor_index import PhonemeAnchorIndex
from qwen_hotword.phonemes.coverage import load_phoneme_vocab

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "examples/zh_en_ascend/live"), str(ROOT / "examples/zh_en_rag_kit")]
from run_delivery import registry  # noqa: E402
from run_live import LiveIndex  # noqa: E402
from store import BASE, Store, sha  # noqa: E402


@pytest.fixture()
def store(tmp_path: Path) -> Store:
    p = tmp_path / BASE
    p.parent.mkdir()
    p.write_bytes((ROOT / "configs/zh_en_joint2351.v1.jsonl").read_bytes())
    (tmp_path / "manifest.json").write_text(json.dumps({"files": {BASE: sha(p)}}))
    return Store(tmp_path)


def test_live_swap_retains_inflight_context_and_last_good(store: Store) -> None:
    vocab = load_phoneme_vocab(ROOT / "configs/phonemes/zh_en_mfa_g2p_vocab.v1.0.json")
    ids = [3, 6, 7]
    pron = dict(
        token_ids=ids,
        phoneme_tokens=[vocab.tokens[i] for i in ids],
        languages=["en"],
        sources=["fixture"],
    )

    def build(path: Path) -> Any:
        es, _ = registry(path, vocab)
        return PhonemeAnchorIndex(es), {e.hotword_id: e.surface for e in es}

    def found(pair: Any) -> bool:
        index, lookup = pair
        return "Live Fixture" in [lookup[i] for i in index.query(ids).exact_hotword_ids]

    live = LiveIndex(store, build(store.base), build)
    _, old = live.begin_sentence()
    added = store.change("add", "en", "Live Fixture", pron)
    assert store.change("add", "en", "live   fixture", pron) == added
    new, current = live.begin_sentence()
    assert new == added and found(current) and not found(old)
    assert live.begin_sentence()[1] is current
    removed = store.change("remove", "en", "Live Fixture")
    assert found(current) and not found(live.begin_sentence()[1])
    assert live.version == removed
    store.pointer.write_text("f" * 64)
    assert live.begin_sentence()[0] == removed


def test_parallel_writers_and_language_ownership(store: Store) -> None:
    def add(index: int) -> str:
        return store.change(
            "add",
            "zh",
            f"fixture{index}",
            dict(token_ids=[2], phoneme_tokens=["f"], languages=["zh"], sources=[]),
        )

    with ThreadPoolExecutor(max_workers=4) as ex:
        assert len(set(ex.map(add, range(4)))) == 4
    store.change(
        "add",
        "en",
        "fixture1",
        dict(token_ids=[2], phoneme_tokens=["f"], languages=["en"], sources=[]),
    )
    store.change("remove", "zh", "fixture1")
    table = {
        r["surface"]: r
        for r in map(json.loads, store.path(store.version()).read_text().splitlines())
    }
    assert set(table) >= {f"fixture{i}" for i in range(4)}
    assert table["fixture1"]["pronunciations"][0]["languages"] == ["en"]
