"""CPU-only bilingual G2P workload and resident Top1 worker for latency experiments."""

from __future__ import annotations

import importlib
import math
import os
import random
import re
import sqlite3
import time
import unicodedata
from collections.abc import Iterator
from pathlib import Path
from typing import Any, NamedTuple

from qwen_hotword.phonemes.coverage import load_phoneme_vocab, tokenize_ipa_to_vocab
from qwen_hotword.phonemes.mfa_v03_assets import pin
from qwen_hotword.phonemes.mfa_v03_runtime import input_profile, missing_graphemes, run
from qwen_hotword.training.zh_en_common import read, rows, save_rows
from qwen_hotword.training.zh_en_labels import HAN, frontend

BATCHES = (1, 10, 100, 500, 1000, 4000)
DIGITS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
READINGS = {
    "4S店": "四 ess 店",
    "无线AP": "无线 ay pee",
    "B站": "bee 站",
    "PM2.5": "pee em two point five",
    "2.4G": "two point four gee",
    "4K": "four kay",
}


class Term(NamedTuple):
    surface: str
    spoken: str
    lang: str
    group: str
    source: str


def term(surface: str, source: str, accent: str = "us") -> Term:
    # Numbers and acronyms here define benchmark inputs, not production pronunciation policy.
    spoken = READINGS.get(surface, surface)
    if HAN.search(surface):
        from qwen_hotword.evaluation.zh_light import SPOKEN

        spoken = SPOKEN.get(surface, spoken)
        spoken = (
            spoken.casefold()
            .replace("agentos", " agent oh ess ")
            .replace("tv", " tee vee ")
            .replace("2026", "二零二六")
            .replace("1.5", "一点五")
            .replace("2", "二")
            .replace("1", "一")
        )
        if re.search("[a-z]", spoken):
            group = "zh_en"
        elif len(surface) <= 2:
            group = "zh_short"
        elif len(surface) <= 5:
            group = "zh_medium"
        else:
            group = "zh_long"
        return Term(surface, spoken.strip(), "zh", group, source)
    spoken = re.sub(r"[0-9]", lambda m: " " + DIGITS[int(m[0])] + " ", spoken)
    spoken = " ".join(spoken.casefold().split())
    group = "en_phrase" if " " in spoken else accent
    return Term(surface, spoken, accent, group, source)


def supplement(root: Path, cfg: dict[str, Any]) -> Iterator[tuple[str, str]]:
    db = root / cfg["source_run"] / "pronunciations.sqlite"
    if db.is_file():
        connection = sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)
        try:
            # Only the spelling column is read. Do not sample by past G2P success.
            words = [
                r[0]
                for r in connection.execute(
                    "SELECT DISTINCT word FROM words WHERE lang IN ('us','uk') ORDER BY word"
                )
                if re.fullmatch("[a-z]{4,12}", r[0])
            ]
        finally:
            connection.close()
        random.Random(1216).shuffle(words)
        for w in words:
            yield w, "training_spellings"
    foundation = read(root / cfg["foundation_config"])
    path = root / foundation["models"]["us"]["directory"]
    name = "dictionary/english_us_mfa.dict"
    dictionary = path.parent.parent / name
    spec = read(root / "configs/mfa_v03_foundation.workzone.json")["models"]["en"]
    pin(dictionary, spec["files"][name]["sha256"])
    with dictionary.open(encoding="utf8") as stream:
        words = sorted({line.split("\t", 1)[0] for line in stream})
    random.Random(1216).shuffle(words)
    for w in words:
        if re.fullmatch("[a-z]{4,12}", w):
            yield w, "dictionary_spellings"


def workload(root: Path, cfg: dict[str, Any]) -> list[Term]:
    light = read(root / "configs/zh_light_eval.workzone.json")
    path = root / light["previous_table"]
    pin(path, light["previous_table_sha256"])
    unique = {r["surface"].casefold(): r["surface"] for r in rows(path)}
    for file in (root / light["word_list"], root / "configs/zh_en_ascend_additions.txt"):
        for w in re.split("[、\n]", file.read_text(encoding="utf8")):
            if w.strip():
                unique.setdefault(w.strip().casefold(), w.strip())
    if len(unique) != 2696:
        raise ValueError("expected 2696 bilingual business surfaces")
    items = [term(w, "joint2696") for w in unique.values()]
    for word, source in supplement(root, cfg):
        if word.casefold() in unique:
            continue
        unique[word.casefold()] = word
        items.append(term(word, source, "uk" if len(items) % 2 else "us"))
        if len(items) == max(BATCHES):
            break
    if len(items) != max(BATCHES):
        raise ValueError("insufficient unique English supplements")
    random.Random(183).shuffle(items)
    return items


def units(item: Term) -> list[tuple[str, str]]:
    return [(u["language"], u["word"]) for u in frontend(item.spoken, item.lang)]


def reference(directory: Path, items: list[Term]) -> list[tuple[int, ...]]:
    """Run the original file-based worker once on all distinct frontend units."""
    req, dest = directory / "input.jsonl", directory / "original.jsonl"
    sequences = []
    for item in items:
        try:
            sequences.append(units(item))
        except ValueError:
            sequences.append([])
    keys = dict.fromkeys(key for seq in sequences for key in seq)
    save_rows(req, (dict(language=g, word=w) for g, w in keys))
    config = read(directory / "g2p_worker_config.json")
    run(config, directory / "g2p_assets", directory, req, dest)
    lookup = {}
    for r in rows(dest):
        valid = r["status"] == "ok" and r["candidates"][0]["usable"]
        lookup[r["language"], r["word"]] = r["candidates"][0]["token_ids"] if valid else []
    if set(lookup) != set(keys):
        raise ValueError("original MFA output incomplete")
    return [
        tuple(t for k in seq for t in lookup[k]) if all(lookup[k] for k in seq) else ()
        for seq in sequences
    ]


class Conversion(NamedTuple):
    ids: tuple[int, ...]
    error: str = ""
    units: int = 0
    rewrite_seconds: float = 0.0


class Resident:
    """Use the same official G2P models as the sealed worker, retaining only model state."""

    def __init__(self, directory: Path):
        generator = importlib.import_module("montreal_forced_aligner.g2p.generator")
        fst = importlib.import_module("pynini")
        symbols = importlib.import_module("pywrapfst").SymbolTable
        config = read(directory / "g2p_worker_config.json")
        self.vocab = load_phoneme_vocab(config["vocab"])
        self.models = {}
        for lang, spec in config["models"].items():
            folder = directory / "g2p_assets" / lang / "g2p" / spec["dialect"]
            meta = read(folder / "meta.json")
            phones = symbols.read_text(str(folder / "phones.txt"))
            letters = symbols.read_text(str(folder / "graphemes.txt"))
            model = fst.Fst.read(str(folder / "model.fst"))
            model.set_input_symbols(letters)
            model.set_output_symbols(phones)
            rewrite = generator.PhonetisaurusRewriter(
                model,
                letters,
                phones,
                num_pronunciations=1,
                strict=True,
                grapheme_order=meta["grapheme_order"],
                sequence_separator=meta["sequence_separator"],
                graphemes=set(meta["graphemes"]),
                unicode_decomposition=meta["unicode_decomposition"],
            )
            self.models[lang] = (
                meta,
                {letters.find(i) for i in range(letters.num_symbols())},
                rewrite,
            )

    def convert(self, item: Term) -> Conversion:
        elapsed = 0.0
        seq = units(item)
        lookup = {}
        for key in dict.fromkeys(seq):
            lang, word = key
            word = unicodedata.normalize("NFC", word).casefold()
            meta, symbols, rewrite = self.models[lang]
            effective, _ = input_profile(word, meta, symbols, allow_exact_nfc=False)
            if missing_graphemes(word, effective, symbols):
                raise ValueError("unsupported_graphemes")
            start = time.perf_counter()
            result = next(iter(rewrite(word)), None)
            elapsed += time.perf_counter() - start
            if result is None or not math.isfinite(float(result.score)):
                raise ValueError("no_valid_pronunciation")
            phones = tokenize_ipa_to_vocab(result.pronunciation, self.vocab)
            if not phones.token_ids or phones.oov_units or min(phones.token_ids) < 2:
                raise ValueError("invalid_phones")
            lookup[key] = phones.token_ids
        return Conversion(
            tuple(t for k in seq for t in lookup[k]), units=len(lookup), rewrite_seconds=elapsed
        )


_engine: Resident
_barrier: Any


def prepare_worker(directory: Path, barrier: Any) -> None:
    global _engine, _barrier
    _barrier = barrier
    os.environ["MFA_ROOT_DIR"] = str(directory / "mfa" / str(os.getpid()))
    _engine = Resident(directory)
    for item in (term("天翼看家", "warm"), term("home", "warm"), term("home", "warm", "uk")):
        _engine.convert(item)


def convert(item: Term) -> Conversion:
    try:
        return _engine.convert(item)
    except Exception as error:
        return Conversion((), f"{type(error).__name__}: {error}"[:200])


def ready() -> int:
    _barrier.wait(timeout=300)
    return os.getpid()
