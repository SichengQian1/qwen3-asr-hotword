"""Read Arabic recording scripts from XLSX without an Excel runtime."""

from __future__ import annotations

import posixpath
import re
import unicodedata
import xml.etree.ElementTree as ET
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from zipfile import ZipFile


def _text(node: ET.Element) -> str:
    # Plain text or rich runs. Excel's optional phonetic annotations are separate.
    parts = node.findall("{*}t") + node.findall("{*}r/{*}t")
    return "".join(part.text or "" for part in parts)


def _rows(book: ZipFile, member: str, shared: list[str]) -> Iterator[tuple[int, dict[str, str]]]:
    with book.open(member) as stream:
        sheet = ET.parse(stream)
    for index, row in enumerate(sheet.iterfind("{*}sheetData/{*}row"), 1):
        cells: dict[str, str] = {}
        for cell in row.iterfind("{*}c"):
            ref = cell.attrib["r"]
            column = ref.rstrip("0123456789")
            kind = cell.get("t")
            value = cell.findtext("{*}v", "")
            inline = cell.find("{*}is")
            if kind == "inlineStr" and inline is not None:
                value = _text(inline)
            elif kind == "s":
                if not value.isdecimal() or int(value) >= len(shared):
                    raise ValueError(f"{member} {ref} 共享字符串索引无效")
                value = shared[int(value)]
            elif kind == "e" or (cell.find("{*}f") is not None and not value):
                raise ValueError(f"{member} {ref} 请将错误或无缓存的公式转成文本")
            value = " ".join(value.split())
            if value:
                cells[column] = value
        if cells:
            yield int(row.get("r", str(index))), cells


def _sheets(book: ZipFile) -> Iterator[tuple[str, Iterator[tuple[int, dict[str, str]]]]]:
    rels = ET.fromstring(book.read("xl/_rels/workbook.xml.rels"))
    members = {
        rel.attrib["Id"]: posixpath.normpath(posixpath.join("/xl", rel.attrib["Target"]))[1:]
        for rel in rels
        if rel.get("Type", "").endswith("/worksheet") and rel.get("TargetMode") != "External"
    }
    shared: list[str] = []
    if "xl/sharedStrings.xml" in book.namelist():
        shared = [_text(item) for item in ET.fromstring(book.read("xl/sharedStrings.xml"))]
    workbook = ET.fromstring(book.read("xl/workbook.xml"))
    for sheet in workbook.iterfind("{*}sheets/{*}sheet"):
        key = next(k for k in sheet.attrib if k.endswith("}id"))
        member = members.get(sheet.attrib[key])
        if member:
            yield sheet.attrib["name"], _rows(book, member, shared)


def _heading(value: str) -> str:
    label = "".join(unicodedata.normalize("NFKC", value).split())
    return re.sub(r"(录音句|例句)$", "", label)


def read_sheets(path: Path, group: str) -> list[dict[str, Any]]:
    """Read one record per target row, preserving distinct IDs for repeated surfaces."""
    speakers: tuple[str, ...]
    if group == "homophones":
        targets = ["目标词", "目标词"]
        speakers = ("男声", "女声")
    elif group == "keywords":
        targets = ["关键词", "多词表达"]
        speakers = ("男1", "男2", "女")
    else:
        raise ValueError(f"未知测试集 {group}")

    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    found: list[str] = []
    with ZipFile(path) as book:
        for title, rows in _sheets(book):
            for _, cells in rows:
                labels = {_heading(value): col for col, value in cells.items()}
                if group == "keywords" and "女声" in labels:
                    labels.setdefault("女", labels["女声"])
                code_col = labels.get("词条编号") or labels.get("编号")
                target = next((t for t in targets if t in labels), "")
                if code_col and target:
                    break
            else:
                continue
            if not all(s in labels for s in speakers):
                raise ValueError(f"{path.name} {title} 缺少录音句列，实际表头 {list(labels)}")
            start = len(records)
            for number, cells in rows:
                code = cells.get(code_col, "").upper()
                surface = cells.get(labels[target], "")
                sentences = {s: cells[labels[s]] for s in speakers if labels[s] in cells}
                if not code and not surface and not sentences:
                    continue
                if not code or not surface or code in seen:
                    raise ValueError(
                        f"{path.name} {title} 第{number}行编号重复或缺少编号/目标词 {code}"
                    )
                seen.add(code)
                records.append(
                    {
                        "sheet": title,
                        "row": number,
                        "code": code,
                        "surface": surface,
                        "sentences": sentences,
                        "category": cells.get(labels.get("场景类别", ""), ""),
                        "pair": cells.get(labels.get("组号", ""), ""),
                    }
                )
            if len(records) == start:
                raise ValueError(f"{path.name} {title} 缺少目标词条")
            found.append(target)
    if sorted(found) != sorted(targets):
        raise ValueError(f"{path.name} 应有两张分表 {targets}，找到 {found}")
    return records
