from __future__ import annotations

import json
import os
import subprocess
import sys
import wave
from pathlib import Path
from string import ascii_uppercase
from typing import Any
from xml.sax.saxutils import escape
from zipfile import ZipFile

import pytest

from qwen_hotword.evaluation.egy_excel_targets import candidates, link_recordings
from qwen_hotword.evaluation.egy_xlsx import read_sheets
from qwen_hotword.phonemes.mfa_v03_assets import sha, write_json
from scripts import evaluate_egy_excel as runner
from scripts import evaluate_egy_external as external


def write_book(path: Path, sheets: dict[str, list[list[str]]]) -> None:
    """Use sparse cells, a leading blank column and a mix of inline and shared text."""
    tabs, rels = [], []
    with ZipFile(path, "w") as archive:
        archive.writestr(
            "xl/sharedStrings.xml",
            "<sst><si><r><t>صباح </t></r><r><t>الخير</t></r><rPh><t>ignored</t></rPh></si></sst>",
        )
        for number, (title, rows) in enumerate(sheets.items(), 1):
            member = f"worksheets/test{number}.xml"
            target = f"/xl/{member}" if number == 1 else member
            tabs.append(f'<sheet name="{title}" r:id="r{number}"/>')
            rels.append(f'<Relationship Id="r{number}" Type="doc/worksheet" Target="{target}"/>')
            body = []
            for n, values in enumerate(rows, 1):
                cells = []
                for i, value in enumerate(values, 1):
                    ref = ascii_uppercase[i] + str(n)
                    if value == "#shared":
                        cells.append(f'<c r="{ref}" t="s"><v>0</v></c>')
                    elif value:
                        cells.append(
                            f'<c r="{ref}" t="inlineStr"><is><t>{escape(value)}</t></is></c>'
                        )
                body.append(f'<row r="{n}">{"".join(cells)}</row>')
            archive.writestr(
                f"xl/{member}",
                f"<worksheet><sheetData>{''.join(body)}</sheetData></worksheet>",
            )
        archive.writestr(
            "xl/workbook.xml",
            f'<workbook xmlns:r="urn:rels"><sheets>{"".join(tabs)}</sheets></workbook>',
        )
        archive.writestr(
            "xl/_rels/workbook.xml.rels", f"<Relationships>{''.join(rels)}</Relationships>"
        )


def test_keywords_headers_and_rich_phrases(tmp_path: Path) -> None:
    path = tmp_path / "keywords.xlsx"
    speakers = ["男1　录音句", "男２ 录音句", "女　录音句", "场景类别"]
    write_book(
        path,
        {
            "说明": [["标题"]],
            "单词": [
                ["标题"],
                ["编号", "关键词", *speakers],
                ["sw0001", "  إنَّ  ", "أ", "", "ب", "日常"],
                [],
            ],
            "多词表达 MW": [
                ["编号", "级别", "多词表达", *speakers],
                ["MW0001", "A", "#shared", "ج", "د", "ه"],
            ],
        },
    )
    single, phrase = read_sheets(path, "keywords")
    assert single == {
        "sheet": "单词",
        "row": 3,
        "code": "SW0001",
        "surface": "إنَّ",
        "sentences": {"男1": "أ", "女": "ب"},
        "category": "日常",
        "pair": "",
    }
    assert phrase["surface"] == "صباح الخير"
    assert phrase["sentences"] == {"男1": "ج", "男2": "د", "女": "ه"}


def test_homophones_repeated_surface_different_codes(tmp_path: Path) -> None:
    path = tmp_path / "homophones.xlsx"
    header = ["组号", "词条编号", "目标词", "英文释义", "男声例句", "女声例句"]
    sheets = {
        "埃及方言": [header, ["EG01", "EG01A", "قلم", "pen", "أ", "ب"]],
        "现代标准语": [header, ["MS30", "MS30A", "قلم", "pen", "ج", "د"]],
    }
    write_book(path, sheets)
    egypt, standard = read_sheets(path, "homophones")
    assert egypt["surface"] == standard["surface"] == "قلم"
    assert egypt["sentences"] == {"男声": "أ", "女声": "ب"}
    assert standard["code"] == "MS30A" and standard["pair"] == "MS30"
    sheets["现代标准语"].append(["MS30", "MS30B", ""])
    write_book(path, sheets)
    with pytest.raises(ValueError, match="现代标准语 第3行"):
        read_sheets(path, "homophones")
    del sheets["现代标准语"]
    write_book(path, sheets)
    with pytest.raises(ValueError, match="两张分表"):
        read_sheets(path, "homophones")


def test_link_by_recording_id_or_sentence_never_by_guessing() -> None:
    book = [
        dict(code=code, sheet="单词", row=i, surface=word, sentences={"女": text}, pair="")
        for i, (code, word, text) in enumerate(
            [
                ("SW0001", "بعدين", "وبعدين إحنا فين؟"),
                ("SW0002", "إحنا", "إحنا هنا"),
                ("SW0003", "هنا", "إحنا هنا"),
            ]
        )
    ]
    table = candidates({"homophones": [], "keywords": book})
    for term in table:
        term["pronunciation"] = {"status": "active"}
    items: list[dict[str, Any]] = [
        {"id": uid, "text": text, "expected_ids": []}
        for uid, text in [
            ("1", "وبعدين احنا فين"),
            ("2", "إحنا هنا"),
            ("3/SW0003_m2", "إحنا هنا"),
            ("4/sw0002-f", "وبعدين إحنا فين؟"),
            ("SW0001", "وبعدين"),
            ("6", "بعدين إحنا"),
        ]
    ]
    result = link_recordings("keywords", items, book, table)
    assert result["assigned_samples"] == 3
    assert [item["assignment_method"] for item in items] == [
        "normalized_sentence",
        "ambiguous",
        "code_and_sentence",
        "conflict",
        "code",
        "unmatched",
    ]
    assert items[0]["assignment"]["surface"] == "بعدين"
    assert items[2]["assignment"]["surface"] == "هنا"


def test_104_writable_storage_and_bind_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "project"
    repo.mkdir()
    monkeypatch.chdir(repo)
    monkeypatch.setattr(runner, "ROOT", repo)
    info = tmp_path / "mountinfo"
    monkeypatch.setattr(runner, "MOUNTINFO", info)
    store = tmp_path / "104"
    primary = store / "user/project/outputs"
    primary.mkdir(parents=True)
    config = {"project": str(repo), "outputs_root": str(primary), "nfs_export": "server:/export"}
    dev = tmp_path.stat().st_dev
    mount = f"1 0 {os.major(dev)}:{os.minor(dev)} / {store} rw - nfs4 server:/export rw"
    for invalid in (
        "",
        mount.replace("rw", "ro"),
        mount.replace("nfs4", "ext4"),
        mount.replace("server", "elsewhere"),
    ):
        info.write_text(invalid)
        with pytest.raises(ValueError, match="NFS4"):
            runner.output_storage(config)
    info.write_text(mount)
    assert runner.output_storage(config) == primary
    bind = repo / "outputs"
    primary.rename(bind)
    info.write_text(mount.replace(f"/ {store}", f"/user/project/outputs {bind}"))
    assert runner.output_storage(config) == bind
    info.write_text(mount.replace(f"/ {store}", f"/other/project/outputs {bind}"))
    with pytest.raises(ValueError, match="NFS4"):
        runner.output_storage(config)


def test_workbook_evaluation_delivery_and_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    pytest.importorskip("soundfile")
    homophones, keywords = tmp_path / "h.xlsx", tmp_path / "k.xlsx"
    header = ["组号", "词条编号", "目标词", "男声例句", "女声例句"]
    write_book(
        homophones,
        {
            "埃及方言": [
                header,
                ["EG01", "EG01A", "قلم", "أحتاج قلم"],
                ["EG01", "EG01B", "ألم", "عندي ألم"],
            ],
            "现代标准语": [header, ["MS02", "MS02A", "قلم", "أين قلم"]],
        },
    )
    speakers = ["男1　录音句", "男2　录音句", "女　录音句"]
    write_book(
        keywords,
        {
            "单词": [["编号", "关键词", *speakers], ["SW0001", "بعدين", "وبعدين قلم"]],
            "多词表达": [
                ["编号", "级别", "多词表达", *speakers],
                ["MW0001", "A", "#shared", "صباح الخير"],
            ],
        },
    )
    for group, name, sentence in [
        ("homophones", "EG01A_m", "أحتاج قلم"),
        ("homophones", "2", "عندي ألم"),
        ("keywords", "1", "وبعدين قلم"),
        ("keywords", "MW0001_F", "صباح الخير"),
    ]:
        base = tmp_path / group / name
        base.parent.mkdir(exist_ok=True)
        with wave.open(str(base.with_suffix(".wav")), "wb") as stream:
            stream.setnchannels(1)
            stream.setsampwidth(2)
            stream.setframerate(16000)
            stream.writeframes(b"\x00\x00" * 48000)
        base.with_suffix(".txt").write_text(sentence, encoding="utf-8")
    config = {
        "datasets": {g: str(tmp_path / g) for g in ("keywords", "homophones")},
        "workbooks": {"keywords": str(keywords), "homophones": str(homophones)},
        "corpus_config": "configs/egy_corpus_retrieval.workzone.json",
    }

    def assets(cfg: dict[str, Any], storage: Path) -> dict[str, Any]:
        return {
            "files": {str(p): sha(p) for p in [homophones, keywords]},
            "head": "mock",
            "model": "mock",
            "expected": {"best_epoch": 29},
            "vocab": str(runner.ROOT / "configs/phonemes/en_ar_native_ipa_vocab.v1.1.json"),
        }

    def fake_frontend(out: Path, _: Path) -> None:
        entries = json.loads((out / "candidates.json").read_text())
        assert sorted(e["surface"] for e in entries) == sorted(
            ["قلم", "ألم", "بعدين", "صباح الخير"]
        )
        for entry in entries:
            if entry["surface"] == "بعدين":
                entry["pronunciation"] = {"status": "inactive", "reason": "no_analysis"}
            else:
                entry["pronunciation"] = {"status": "active", "label": {"phones": ["a"] * 4}}
        write_json(out / "table.json", entries)

    def predict(
        table: list[dict[str, Any]], waveform: Any, vocab: Any, *, saved_raw_rank_depth: int
    ) -> Any:
        words = {"ألم", "صباح الخير"} if len(waveform) == 32000 else {"ألم"}
        return {
            "selected_matches": [
                {"hotword_id": e["id"], "surface": e["surface"], "score": 0.9}
                for e in table
                if e["surface"] in words
            ]
        }

    monkeypatch.setattr(runner, "assets", assets)
    monkeypatch.setattr(runner, "phonemize", fake_frontend)
    monkeypatch.setattr(external, "load_detector", lambda model, head, table, vocab: table)
    monkeypatch.setattr(external, "_retrieve_waveform", predict)
    out = tmp_path / "run"
    result = runner.evaluate(config, tmp_path, out, 4)
    runner.print_results(result)
    assert "1/2 (50.00%)" in capsys.readouterr().out
    assert result["status"] == "completed"
    assert result["sample_count"] == 4 and result["active_entries"] == 3
    assert result["coverage"]["keywords"]["assigned_inactive"] == 1
    mode = "RAG_top7_stream"
    egypt = result["assigned"]["by_sheet"]["homophones"]["埃及方言"]
    assert egypt[mode]["last_context"]["expected_target_sample_pairs"] == 2
    assert result["assigned"]["by_source"]["homophones"][mode]["last_context"]["target_hits"] == 1
    words = result["assigned"]["by_source"]["keywords"][mode]
    assert words["ever_delivered"]["target_recall"] == 0.5
    assert words["last_context"]["target_recall"] == 0
    with ZipFile(out / "delivery.zip") as z:
        assert z.testzip() is None
        assert len(z.namelist()) == 3
        manifest = json.loads(z.read("delivery/audio_manifest.json"))
        assert "assignment" not in manifest["egy_keywords@@ar"]["keywords/1"]
        assert "text" not in manifest["egy_keywords@@ar"]["keywords/1"]
    subprocess.run(
        [
            sys.executable,
            str(runner.ROOT / "tests/fixtures/stream_interface_v1_validator.py.txt"),
            "--ctx",
            str(out / "delivery/stream_contexts.json"),
            "--durations",
            str(out / "delivery/durations.json"),
        ],
        check=True,
        capture_output=True,
    )
    monkeypatch.setattr(external, "load_detector", lambda *_: pytest.fail("unexpected GPU load"))
    assert runner.evaluate(config, tmp_path, out, 5)["computed_audio"] == 0
    keywords.write_bytes(keywords.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="sealed identity"):
        runner.evaluate(config, tmp_path, out, 4)
