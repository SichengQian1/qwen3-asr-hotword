"""Same-logits CPU-reference vs device edit-distance benchmark on the H200 work zone."""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "examples/zh_en_rag_kit")]


from qwen_hotword.phonemes.coverage import load_phoneme_vocab
from qwen_hotword.phonemes.mfa_v03_assets import pin, sha
from qwen_hotword.training.zh_en_common import read, rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", type=int, help="allocated physical H200")
    p.add_argument("--table", type=Path)
    p.add_argument(
        "--compare-shortlists", action="store_true", help="compare batched Anchor Top64 and Top32"
    )
    p.add_argument(
        "--fixture", choices=["cpu", "mps"], help="local synthetic logits, 2351 real surfaces"
    )
    p.add_argument("--per-group", type=int, default=4)
    p.add_argument("--repeats", type=int, default=2)
    a = p.parse_args()
    if a.repeats < 1 or a.per_group < 1 or (a.gpu is None) == (a.fixture is None):
        p.error("choose --gpu N or --fixture cpu/mps; --per-group must be positive")
    if a.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    import torch
    from run_delivery import registry, sample_rows

    from qwen_hotword.hotwords.anchor_index import AnchorIndexConfig, PhonemeAnchorIndex
    from qwen_hotword.hotwords.scoring import HotwordScoringConfig
    from qwen_hotword.inference.external_keyword_retrieval import _load_detector
    from qwen_hotword.inference.paired_rag import benchmark, encode_prefix
    from qwen_hotword.inference.stream_context_contract import audio_prefixes

    cfg = read(ROOT / "configs/aishell_original_retrieval.workzone.json")
    vp = ROOT / "configs/phonemes/zh_en_mfa_g2p_vocab.v1.0.json"
    pin(vp, cfg["vocab_sha256"])
    v = load_phoneme_vocab(vp)
    output = ROOT / "outputs"
    output.mkdir(exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="paired_rag_latency_", dir=output))
    if a.fixture:
        table = ROOT / "configs/zh_en_joint2351.v1.jsonl"
    elif a.table:
        table = a.table
    else:
        tables = list(output.glob("zh_en_ascend2696_*/joint2696.jsonl"))
        tables = [t for t in tables if (t.parent / "zh_en_ascend2696.zip").is_file()]
        if not tables:
            import package_zh_en_ascend

            package_zh_en_ascend.main()
            tables = [
                t
                for t in output.glob("zh_en_ascend2696_*/joint2696.jsonl")
                if (t.parent / "zh_en_ascend2696.zip").is_file()
            ]
        table = max(tables, key=lambda t: t.stat().st_mtime_ns)
    entries, owners = registry(table, v)
    if not a.fixture:
        if a.compare_shortlists:
            pin(table, "6cea94564cccea4c5f512e1d729e4d3a5a3e5241ebf33743fdf9db3604c1ff05")
        pin(table, read(table.parent / "word_audit.json")["table_sha256"])
        if (len(entries), len({e.surface for e in entries})) != (2697, 2696):
            raise ValueError("expected sealed bilingual 2696 table")
    device = a.fixture or "cuda:0"
    if a.fixture:
        torch.set_num_threads(1)
        d = SimpleNamespace(
            device=device,
            anchor_index=PhonemeAnchorIndex(entries, config=AnchorIndexConfig()),
            hotword_by_id={e.hotword_id: e for e in entries},
            anchor_shortlist_size=64,
            anchor_start_radius=2,
            scoring_config=HotwordScoringConfig(**cfg["scoring"]),
        )

        def fixture_inputs() -> Any:
            rng = random.Random(731)
            for i in range(64):
                e = rng.choice(entries)
                ids = [rng.randrange(2, len(v.tokens)) for _ in range(i % 17)] + list(e.token_ids)
                if i % 3 == 1:
                    ids.pop(-1)
                if i % 7 == 6:
                    ids = []
                path = [0]
                for t in ids:
                    path.extend([t, t, 0])
                logits = torch.zeros((len(path), len(v.tokens)))
                logits[torch.arange(len(path)), path] = 8
                yield str(i), 0, logits.to(device), torch.tensor(len(path), device=device), None

        inputs = fixture_inputs()
        identity = dict(scope="synthetic_logits_local", seed=731)
    else:
        checkpoint = ROOT / cfg["training_run"] / "head/ctc_head_best.pt"
        pin(checkpoint, cfg["required_checkpoint_sha256"])
        model = Path(read(ROOT / cfg["training_config"])["model"])
        for name, checksum in read(ROOT / cfg["training_run"] / "model_identity.json").items():
            pin(model / name, checksum)
        source = read(ROOT / "configs/zh_en_stream2351_probe.workzone.json")
        groups: dict[str, list[Any]] = {}
        for r in rows(Path(source["home_meta"])):
            parsed = re.fullmatch(r"(val_(?:v1|v2|n1|n2))_(zh|en)_\d+", r["id"])
            if parsed and r["status"] == "ok":
                groups.setdefault(parsed[1] + "@@" + parsed[2], []).append(r)
        if len(groups) != 8:
            raise ValueError(f"expected 8 smart-home groups; found {list(groups)}")
        records = []
        targets = {}
        rng = random.Random(731)
        for key, group in sorted(groups.items()):
            for r in rng.sample(sorted(group, key=lambda x: x["id"]), min(len(group), a.per_group)):
                records.append(
                    dict(
                        sample_id=r["id"],
                        group=key.split("@@")[0],
                        language=key.split("@@")[1],
                        audio_path=r["wav"],
                    )
                )
                targets[r["id"]] = {" ".join(w.casefold().split()) for w in r["keywords"]}
        manifest = out / "samples.jsonl"
        manifest.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))
        if a.compare_shortlists and a.per_group == 4:
            pin(manifest, "18e6a1071f48ff622cf0749db087b8b21ae45d37e48a2e561ac2750d887a202a")
        samples = sample_rows(manifest)
        print(f"Load frozen Qwen and epoch25 Head; {len(samples)} paired recordings", flush=True)
        d = _load_detector(
            model=model,
            checkpoint=checkpoint,
            vocab=v,
            hotwords=entries,
            device=device,
            dtype="bfloat16",
            language="English",
        )

        def recordings() -> Any:
            for i, s in enumerate(samples, 1):
                d.language = {"en": "English", "zh": "Chinese"}[s["language"]]
                for prefix in audio_prefixes(s["audio_path"], s):
                    logits, length = encode_prefix(d, prefix["waveform"])
                    gold = (
                        targets[s["sample_id"]] if prefix["step"] + 1 == s["step_count"] else None
                    )
                    yield s["sample_id"], prefix["step"], logits, length, gold
                print(f"Paired recordings {i}/{len(samples)}", flush=True)

        inputs = recordings()
        identity = dict(
            scope="real_H200_logits_to_delivery",
            head_sha256=sha(checkpoint),
            device_name=torch.cuda.get_device_name(0),
            samples=len(samples),
            manifest_sha256=sha(manifest),
        )
    report = benchmark(
        d,
        entries,
        owners,
        len(v.tokens),
        inputs,
        repeats=a.repeats,
        compare_shortlists=a.compare_shortlists,
    )
    report.update(**identity, table_sha256=sha(table), torch_version=str(torch.__version__))
    dest = out / "report.json"
    dest.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(
        json.dumps(
            {
                k: v
                for k, v in report.items()
                if not a.compare_shortlists or k not in ("differences", "first_mismatches")
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )
    for row in report.get("differences", []):
        for cut in row["truncated_top7"]:
            print(
                f"{row['id']} 第{row['step'] + 1}步：{cut['word']}，"
                f"原初筛第{cut['anchor_rank']}，原交付第{cut['final_rank']}",
                flush=True,
            )
    print("结果文件", dest, flush=True)
    if not a.compare_shortlists and not report["precision_equal"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
