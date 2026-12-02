"""Benchmark boundary: ready CTC logits to deliverable same-step candidates."""

from __future__ import annotations

from time import perf_counter
from typing import Any

import torch

from qwen_hotword.evaluation.zh_en_delivery import GATE
from qwen_hotword.hotwords.batch_edit import BatchEdit
from qwen_hotword.hotwords.scoring import (
    _finish_profiled_matches,
    decode_ctc_posterior,
    profile_anchor_guided_decoded_hotwords,
)
from qwen_hotword.inference.external_keyword_topk_replay import _select
from qwen_hotword.inference.reviewed_joint import collapse_variants
from qwen_hotword.inference.stream_context_contract import candidates
from qwen_hotword.modeling.audio_encoder import extract_padded_ln_post
from qwen_hotword.training.ctc_overfit import build_audio_prompt


def encode_prefix(d: Any, waveform: Any) -> tuple[Any, Any]:
    model, processor = d.wrapper.model, d.wrapper.processor
    batch = processor(
        text=[build_audio_prompt(processor, d.language)],
        audio=[waveform],
        return_tensors="pt",
        padding=True,
    )
    features = batch["input_features"].to(device=model.device, dtype=model.dtype)
    mask = batch["feature_attention_mask"].to(device=model.device)
    enc = extract_padded_ln_post(model.thinker.audio_tower, features, mask, no_grad=True)
    lengths = enc.input_lengths.to(d.device)
    with torch.inference_mode():
        logits = d.head(
            enc.hidden_states.to(device=d.device, dtype=torch.float32), input_lengths=lengths
        )
    return logits[0], d.head.output_lengths(lengths)[0]


def rank(
    d: Any,
    logits: Any,
    steps: Any,
    batch: BatchEdit | None,
    *,
    limit: int | None = None,
    anchor_order: list[str] | None = None,
) -> dict[str, Any]:
    n = int(steps.item())
    decoded = decode_ctc_posterior(logits, input_length=n)
    anchor_started = perf_counter()
    shortlist = d.anchor_index.query(
        tuple(t.token_id for t in decoded),
        confidences=tuple(t.confidence for t in decoded),
        maximum_candidates=d.anchor_shortlist_size if limit is None else limit,
    )
    if anchor_order is not None:
        anchor_order.extend(c.hotword_id for c in shortlist.candidates)
    entries = tuple(d.hotword_by_id[c.hotword_id] for c in shortlist.candidates)
    hints = {c.hotword_id: c.best_offset for c in shortlist.candidates}
    matching_started = perf_counter()
    if batch is None:
        scored = profile_anchor_guided_decoded_hotwords(
            decoded,
            effective_time_steps=n,
            hotwords=entries,
            start_hints=hints,
            maximum_start_delta=d.anchor_start_radius,
            config=d.scoring_config,
        )
    else:
        matches = batch.matches(decoded, entries, hints, d.anchor_start_radius, d.scoring_config)
        scored = _finish_profiled_matches(
            decoded,
            effective_time_steps=n,
            matches=matches,
            matching_seconds=0,
            config=d.scoring_config,
        )
    finished = perf_counter()
    return dict(
        raw_ranked_matches=[m.to_dict() for m in scored.result.ranked_matches],
        shortlist_candidates=len(entries),
        timing=dict(
            anchor_ms=1000 * (matching_started - anchor_started),
            rerank_sort_gate_ms=1000 * (finished - matching_started),
            pure_retrieval_seconds=finished - anchor_started,
            model_retrieval_seconds=finished - anchor_started,
        ),
    )


def deliverable(raw: dict[str, Any], entries: Any, owners: Any) -> list[dict[str, Any]]:
    merged = collapse_variants(raw, entries, owners, GATE)
    return candidates(_select(merged["raw_ranked_matches"], gate=GATE, top_k=7))


def benchmark(
    d: Any,
    entries: Any,
    owners: Any,
    classes: int,
    inputs: Any,
    *,
    repeats: int = 1,
    compare_shortlists: bool = False,
) -> dict[str, Any]:
    """Warm both paths, alternate order within a prefix, time single-request delivery."""
    import math
    import statistics
    import time

    accel = getattr(torch, str(d.device).split(":")[0], None)
    sync = (
        accel.synchronize if accel is not None and hasattr(accel, "synchronize") else lambda: None
    )
    batched = BatchEdit(entries, classes, d.device)
    left, right = ("top64", "top32") if compare_shortlists else ("reference", "batched")
    times: dict[str, list[tuple[float, float]]] = {left: [], right: []}
    differences: list[dict[str, Any]] = []
    equal = {5: 0, 7: 0}
    hits = {k: [0, 0] for k in equal}
    target_pairs = 0
    checked = 0
    mismatches = []

    stage_times: dict[str, list[dict[str, float]]] = {name: [] for name in times}

    def run(
        which: str, logits: Any, length: Any, anchor_order: list[str] | None = None
    ) -> tuple[list[dict[str, Any]], dict[str, float]]:
        limit = {"top64": 64, "top32": 32}.get(which)
        raw = rank(
            d,
            logits,
            length,
            None if which == "reference" else batched,
            limit=limit,
            anchor_order=anchor_order,
        )
        return deliverable(raw, entries, owners), raw["timing"]

    for uid, step, logits, length, final_targets in inputs:
        anchor_orders: dict[str, list[str]] = {left: [], right: []}
        for which in times:
            run(which, logits, length, anchor_orders[which] if compare_shortlists else None)
        sync()
        target_pairs += len(final_targets or ())
        changed_this_prefix: set[int] = set()
        for rep in range(repeats):
            out = {}
            for which in list(times) if (checked + rep) % 2 == 0 else list(reversed(times)):
                sync()
                t, c = time.perf_counter_ns(), time.process_time_ns()
                out[which], timing = run(which, logits, length)
                sync()
                times[which].append(
                    ((time.perf_counter_ns() - t) / 1e6, (time.process_time_ns() - c) / 1e6)
                )
                stage_times[which].append(timing)
            if rep == 0:
                for k in equal:
                    for j, which in enumerate(times):
                        words = {" ".join(m["word"].casefold().split()) for m in out[which][:k]}
                        hits[k][j] += len(words.intersection(final_targets or ()))
            if out[left] != out[right]:
                mismatches.append(dict(id=uid, step=step, repeat=rep, **out))
                changed_k = [k for k in equal if out[left][:k] != out[right][:k]]
                if compare_shortlists and not changed_this_prefix:
                    retained = set(anchor_orders[right])
                    shown = {(c["word"], c["phoneme"]): i for i, c in enumerate(out[left], 1)}
                    cut = [
                        dict(
                            anchor_rank=r,
                            word=owners[key].surface,
                            pronunciation=d.hotword_by_id[key].pronunciation,
                            variant_id=key,
                        )
                        for r, key in enumerate(anchor_orders[left], 1)
                        if key not in retained
                    ]
                    differences.append(
                        dict(
                            id=uid,
                            step=step,
                            **out,
                            changed_k=changed_k,
                            truncated=cut,
                            truncated_top7=[
                                {**c, "final_rank": shown[(c["word"], c["pronunciation"])]}
                                for c in cut
                                if (c["word"], c["pronunciation"]) in shown
                            ],
                            final_targets=sorted(final_targets)
                            if final_targets is not None
                            else None,
                        )
                    )
                changed_this_prefix.update(changed_k)
        for k in equal:
            equal[k] += k not in changed_this_prefix
        checked += 1
    if not checked:
        raise ValueError("no input prefixes")
    metrics = {}
    for which, pairs in times.items():
        wall = sorted(t for t, _ in pairs)
        metrics[which] = dict(
            p50_ms=statistics.median(wall),
            p95_ms=wall[math.ceil(0.95 * len(wall)) - 1],
            mean_cpu_ms=statistics.mean(c for _, c in pairs),
            mean_anchor_ms=statistics.mean(t["anchor_ms"] for t in stage_times[which]),
            mean_rerank_sort_gate_ms=statistics.mean(
                t["rerank_sort_gate_ms"] for t in stage_times[which]
            ),
        )
    report = dict(
        prefixes=checked,
        repeats=repeats,
        matching_prefixes=equal,
        device=str(d.device),
        precision_equal=not mismatches,
        metrics=metrics,
        final_target_pairs=target_pairs,
        final_target_hits_reference_batched=hits,
        final_target_recall={
            str(k): {left: pair[0] / target_pairs, right: pair[1] / target_pairs}
            for k, pair in hits.items()
        }
        if target_pairs
        else None,
        p95_saved_ms=metrics[left]["p95_ms"] - metrics[right]["p95_ms"],
        mismatch_count=len(mismatches),
        first_mismatches=mismatches[:5],
    )
    if compare_shortlists:
        report.pop("final_target_hits_reference_batched")
        report.update(
            comparison="batched_top64_vs_batched_top32",
            final_target_hits={k: {left: h[0], right: h[1]} for k, h in hits.items()},
            changed_prefixes={k: checked - v for k, v in equal.items()},
            differences=differences,
        )
    return report
