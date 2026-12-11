import hashlib
import json
import threading
import wave
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from qwen_hotword.multispeaker.service import Handler, catalog, model_handler, server, ui_handler


@contextmanager
def live(handler: type[Handler]) -> Iterator[str]:
    with server("127.0.0.1", 0, handler) as http:
        thread = threading.Thread(target=http.serve_forever)
        thread.start()
        try:
            yield f"http://127.0.0.1:{http.server_port}"
        finally:
            http.shutdown()
            thread.join()


def test_mix_only_wire_and_reference(tmp_path: Path) -> None:
    path = tmp_path / "mix.wav"
    with wave.open(str(path), "wb") as w:
        w.setparams((1, 2, 16000, 0, "NONE", ""))
        w.writeframes(bytes(320))
    wav = path.read_bytes()
    row = dict(
        id="trial",
        reference="只有页面可以看到这句话",
        audio="mix.wav",
        sha256=hashlib.sha256(wav).hexdigest(),
    )
    (tmp_path / "manifest.jsonl").write_text(json.dumps(row))
    rows = catalog(tmp_path)
    received = []

    def infer(p: Path) -> str:
        received.append(p.read_bytes())
        return "模型实际结果"

    with live(model_handler(infer)) as api:
        assert json.load(urlopen(api + "/health")) == {"status": "ready"}
        models = {"q": {"url": api + "/transcribe", "label": "基模"}}
        with live(ui_handler(rows, models, b"page")) as ui:
            c = json.load(urlopen(ui + "/api/catalog"))
            assert c["samples"][0]["reference"] == row["reference"]
            assert "path" not in c["samples"][0] and "url" not in c["models"][0]
            assert urlopen(ui + "/audio/0").read() == wav
            req = Request(
                ui + "/api/transcribe",
                data=b'{"sample":0,"model":"q"}',
                headers={"Content-Type": "application/json"},
            )
            assert json.load(urlopen(req))["text"] == "模型实际结果"
            assert received == [wav]
            req.data = b'{"sample":-1,"model":"q"}'
            with pytest.raises(HTTPError, match="400"):
                urlopen(req)
            with pytest.raises(HTTPError, match="404"):
                urlopen(ui + "/audio/../../manifest.jsonl")
    path.write_bytes(b"modified")
    with pytest.raises(ValueError, match="校验失败"):
        catalog(tmp_path)
