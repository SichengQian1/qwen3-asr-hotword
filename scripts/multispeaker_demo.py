#!/usr/bin/env python3
"""Run the independent GPU API or CPU-only HTTPS listening UI."""

from __future__ import annotations

import argparse
import os
import socket
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qwen_hotword.demo_v2.https import certificate_context
from qwen_hotword.multispeaker.service import catalog, model_handler, registry, server, ui_handler


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("model")
    a.add_argument("--gpu", type=int, required=True)
    a.add_argument("--model-dir", type=Path, default="/glusterfs_103/models/Qwen3-ASR-1.7B")
    a.add_argument("--port", type=int, default=8011)
    a.add_argument("--bind", default="127.0.0.1")
    u = sub.add_parser("ui")
    u.add_argument("--data", type=Path, default=ROOT.parent / "multi_speaker/realt_zh291")
    u.add_argument("--models", type=Path, default=ROOT / "configs/multispeaker_models.json")
    u.add_argument("--port", type=int, default=8445)
    u.add_argument("--public-host", default="10.44.168.92")
    u.add_argument("--tls-cert", type=Path)
    u.add_argument("--tls-key", type=Path)
    args = p.parse_args()
    if args.cmd == "model":
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
        import torch
        from qwen_asr import Qwen3ASRModel

        print(f"加载 Qwen3-ASR；物理 GPU {args.gpu}，首次加载可能需要几分钟", flush=True)
        if not args.model_dir.is_dir() or not torch.cuda.is_available():
            p.error("请检查模型目录及分配的 GPU")
        model = Qwen3ASRModel.from_pretrained(
            str(args.model_dir),
            dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
            device_map="cuda:0",
            max_inference_batch_size=4,
            max_new_tokens=512,
        )

        def infer(wav: Path) -> str:
            with torch.inference_mode():
                return str(model.transcribe(audio=[str(wav)], language=["Chinese"])[0].text)

        http = server(args.bind, args.port, model_handler(infer))
        print(f"模型 API 就绪：http://{args.bind}:{args.port}/health", flush=True)
    else:
        print(f"正在读取清单及校验混音 WAV：{args.data}", flush=True)
        rows, models = catalog(args.data), registry(args.models)
        page = (ROOT / "examples/multispeaker_ui/index.html").read_bytes()
        ctx = certificate_context(
            ROOT / "outputs/multispeaker_demo/tls", args.public_host, args.tls_cert, args.tls_key
        )
        http = server("0.0.0.0", args.port, ui_handler(rows, models, page))
        http.socket = ctx.wrap_socket(http.socket, server_side=True)
        print(
            f"{len(rows)} 条样本，{len(models)} 个模型；内网访问："
            f"https://{args.public_host}:{args.port}/",
            flush=True,
        )
        print(
            "若需要宿主机转发：python3 scripts/expose_zh_rag_demo.py "
            f"--container {socket.gethostname()} --host-ip {args.public_host} "
            f"--port {args.port}",
            flush=True,
        )
    with http:
        http.serve_forever()


if __name__ == "__main__":
    main()
