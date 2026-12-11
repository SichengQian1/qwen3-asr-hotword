"""HTTP boundary for the mix-only baseline and its independent listening UI."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import tempfile
import threading
import wave
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

MAX = 16 * 1024 * 1024


def catalog(root: Path) -> list[dict[str, Any]]:
    root = root.resolve(strict=True)
    rows, ids = [], set()
    for line in (root / "manifest.jsonl").read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        p = (root / r["audio"]).resolve(strict=True)
        if not p.is_relative_to(root) or p.suffix.lower() != ".wav" or not p.is_file():
            raise ValueError(f"非法清单音频：{p.name}")
        if r["id"] in ids or not str(r["reference"]).strip():
            raise ValueError("重复样本 ID 或空 reference")
        ids.add(r["id"])
        if p.stat().st_size > MAX:
            raise ValueError(f"样本太大：{p.name}")
        if r.get("sha256") and hashlib.sha256(p.read_bytes()).hexdigest() != r["sha256"]:
            raise ValueError(f"WAV 校验失败：{p.name}")
        rows.append(
            {
                **{k: str(r.get(k, "")) for k in ("id", "reference", "speaker", "scene", "device")},
                "path": p,
            }
        )
    if not rows:
        raise ValueError("没有可用的混音样本")
    return rows


class Handler(BaseHTTPRequestHandler):
    def reply(self, status: int, data: bytes, mime: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(data)

    def payload(self, code: int, **data: Any) -> None:
        self.reply(code, json.dumps(data, ensure_ascii=False).encode(), "application/json")

    def body(self, limit: int) -> bytes:
        n = int(self.headers.get("Content-Length", "0"))
        if not 0 < n <= limit:
            raise ValueError("请求大小无效")
        data = self.rfile.read(n)
        if len(data) != n:
            raise ValueError("请求未传完")
        return data


def model_handler(infer: Callable[[Path], str]) -> type[Handler]:
    lock = threading.Lock()

    class Model(Handler):
        def do_GET(self) -> None:
            if self.path == "/health":
                self.payload(200, status="ready")
            else:
                self.send_error(404)

        def do_POST(self) -> None:
            if self.path != "/transcribe":
                self.send_error(404)
                return
            if self.headers.get_content_type() != "audio/wav":
                self.send_error(415)
                return
            try:
                data = self.body(MAX)
                with tempfile.NamedTemporaryFile(suffix=".wav") as f:
                    f.write(data)
                    f.flush()
                    with wave.open(f.name, "rb") as w:
                        if w.getnframes() <= 0:
                            raise ValueError("空 WAV")
                    with lock:
                        text = infer(Path(f.name))
            except (ValueError, EOFError, wave.Error):
                self.payload(400, error="需要有效的 PCM WAV")
                return
            except Exception:
                logging.exception("ASR inference failed")
                self.payload(500, error="识别失败，请查看模型服务终端")
                return
            self.payload(200, text=text)

    return Model


def registry(path: Path) -> dict[str, dict[str, str]]:
    rows = json.loads(path.read_text())
    models = {r["id"]: r for r in rows}
    if (
        not models
        or len(models) != len(rows)
        or any(not r["label"] or not r["url"].startswith(("http://", "https://")) for r in rows)
    ):
        raise ValueError("模型配置为空、URL错误或 ID 重复")
    return models


def ui_handler(
    rows: list[dict[str, Any]], models: dict[str, dict[str, str]], page: bytes
) -> type[Handler]:
    class UI(Handler):
        def do_GET(self) -> None:
            if self.path == "/":
                self.reply(200, page, "text/html; charset=utf-8")
            elif self.path == "/api/catalog":
                self.payload(
                    200,
                    samples=[{k: v for k, v in r.items() if k != "path"} for r in rows],
                    models=[{"id": k, "label": r["label"]} for k, r in models.items()],
                )
            elif (m := re.fullmatch(r"/audio/(\d{1,7})", self.path)) and int(m[1]) < len(rows):
                self.reply(200, rows[int(m[1])]["path"].read_bytes(), "audio/wav")
            else:
                self.send_error(404)

        def do_POST(self) -> None:
            if self.path != "/api/transcribe":
                self.send_error(404)
                return
            if self.headers.get_content_type() != "application/json":
                self.send_error(415)
                return
            try:
                args = json.loads(self.body(4096))
                i, model = args["sample"], models[args["model"]]
                if type(i) is not int or not 0 <= i < len(rows):
                    raise ValueError
            except (ValueError, TypeError, KeyError):
                self.payload(400, error="样本或模型无效")
                return
            try:
                req = Request(
                    model["url"],
                    data=rows[i]["path"].read_bytes(),
                    headers={"Content-Type": "audio/wav"},
                )
                with urlopen(req, timeout=180) as res:
                    text = json.load(res)["text"]
                if not isinstance(text, str):
                    raise ValueError
            except HTTPError as e:
                self.payload(502, error=f"模型服务返回 HTTP {e.code}，请检查模型服务终端")
                return
            except (URLError, OSError, ValueError, KeyError, TypeError):
                self.payload(502, error="模型服务未连接、超时或响应无效；请检查模型服务窗口")
                return
            self.payload(200, text=text)

    return UI


def server(host: str, port: int, handler: type[Handler]) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), handler)
