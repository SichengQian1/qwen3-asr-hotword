"""Exact local Levenshtein reranking. One bit-vector lane per target/start pair."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch

from qwen_hotword.hotwords.registry import HotwordEntry
from qwen_hotword.hotwords.scoring import (
    DecodedPhoneme,
    HotwordMatch,
    HotwordScoringConfig,
    _score_candidate,
)


class BatchEdit:
    """Immutable token masks for one registry snapshot. Longer targets use the reference."""

    def __init__(self, entries: Sequence[HotwordEntry], classes: int, device: str):
        self.index = {e.hotword_id: i for i, e in enumerate(entries)}
        masks = np.zeros((len(entries), classes), dtype=np.int32)
        for i, entry in enumerate(entries):
            if 0 < len(entry.token_ids) <= 30:
                for j, token in enumerate(entry.token_ids):
                    masks[i, token] |= 1 << j
        self.masks = torch.from_numpy(masks).to(device)
        self.device = device
        self.metal = None
        if device.startswith("mps"):
            self.metal = torch.mps.compile_shader("""
            kernel void distances(device int *out, device const int *masks, device const int *seq,
                device const int *slots, device const int *starts, device const int *lengths,
                constant int &width, constant int &classes, uint lane [[thread_position_in_grid]]) {
                int m = lengths[lane], score = m;
                uint high = 1u << (m-1), mask = (1u << m) - 1, pos = mask, neg = 0;
                for (int i=0; i<width; i++) {
                    uint eq = masks[slots[lane]*classes + seq[starts[lane]+i]];
                    uint v = eq | neg, h = (((eq & pos) + pos) ^ pos) | eq;
                    uint plus = neg | ~(h | pos), minus = pos & h;
                    score += int((plus & high) != 0) - int((minus & high) != 0);
                    out[lane*width+i] = score;
                    plus = (plus << 1) | 1;
                    neg = plus & v;
                    pos = ((minus << 1) | ~(v | plus)) & mask;
                }
            }""")

    def distances(
        self, tokens: list[int], slots: list[int], starts: list[int], lengths: list[int], width: int
    ) -> Any:
        """Each column is the distance to one more query token at the same start."""
        device = self.device
        seq = torch.tensor(tokens + [0] * width, dtype=torch.int32, device=device)
        slot = torch.tensor(slots, dtype=torch.int32, device=device)
        start = torch.tensor(starts, dtype=torch.int32, device=device)
        length = torch.tensor(lengths, dtype=torch.int32, device=device)
        if self.metal is not None:
            out = torch.empty((len(slots), width), dtype=torch.int32, device=device)
            self.metal.distances(
                out,
                self.masks,
                seq,
                slot,
                start,
                length,
                width,
                self.masks.shape[1],
                threads=len(slots),
            )
            return out.cpu().numpy()
        if device.startswith("cuda"):
            from qwen_hotword.hotwords.cuda_batch_edit import cuda_distances

            return cuda_distances(self.masks, seq, slot, start, length, width).cpu().numpy()

        # 30 bits keep signed int32 addition in range on all backends.
        pos = (1 << length) - 1
        neg = torch.zeros_like(pos)
        high = 1 << (length - 1)
        score = length
        values = []
        for i in range(width):
            eq = self.masks[slot, seq[start + i]]
            vertical = eq | neg
            horizontal = (((eq & pos) + pos) ^ pos) | eq
            plus = neg | ~(horizontal | pos)
            minus = pos & horizontal
            score = score + ((plus & high) != 0).int() - ((minus & high) != 0).int()
            values.append(score)
            plus = (plus << 1) | 1
            neg = plus & vertical
            pos = ((minus << 1) | ~(vertical | plus)) & ((high << 1) - 1)
        return torch.stack(values, 1).cpu().numpy()

    def matches(
        self,
        decoded: tuple[DecodedPhoneme, ...],
        entries: Sequence[HotwordEntry],
        hints: Mapping[str, int | None],
        radius: int,
        cfg: HotwordScoringConfig,
    ) -> list[HotwordMatch]:
        n = len(decoded)
        tokens = [d.token_id for d in decoded]
        jobs = []
        slots: list[int] = []
        starts: list[int] = []
        lengths: list[int] = []
        result = []
        for e in entries:
            m = len(e.token_ids)
            if m < cfg.minimum_phonemes:
                continue
            hint = hints[e.hotword_id]
            if not n or m > 30:
                result.append(
                    _score_candidate(e, decoded, cfg, start_hint=hint, maximum_start_delta=radius)
                )
                continue
            delta = max(2, (m + 1) // 2)
            hi = min(n, m + delta)
            lo = min(hi, max(1, m - delta))
            first = 0 if hint is None else max(0, min(hint, n - hi) - radius)
            last = n - lo if hint is None else min(n - lo, max(0, hint) + radius)
            row = len(starts)
            count = last - first + 1
            slots.extend([self.index[e.hotword_id]] * count)
            starts.extend(range(first, last + 1))
            lengths.extend([m] * count)
            jobs.append((e, hint, lo, hi, row, row + count))
        if not jobs:
            return result
        width = max(j[3] for j in jobs)
        distances = self.distances(tokens, slots, starts, lengths, width)
        # Group reductions over all candidate/start lanes; ask Python to inspect
        # confidence only at windows tied on both edit ratio and integer distance.
        counts = np.array([stop - row for _, _, _, _, row, stop in jobs])
        rows = np.cumsum(counts) - counts
        group = np.repeat(np.arange(len(jobs)), counts)
        w = np.arange(1, width + 1)[None, :]
        start_grid = np.asarray(starts)[:, None]
        m_grid = np.asarray(lengths)[:, None]
        lo_grid = np.array([j[2] for j in jobs])[group, None]
        hi_grid = np.array([j[3] for j in jobs])[group, None]
        centers = np.array([j[1] if j[1] is not None else -1 for j in jobs])[group, None]
        has_hint = np.array([j[1] is not None for j in jobs])[group, None]
        center = np.maximum(0, np.minimum(centers, n - w))
        valid = (
            (w >= lo_grid)
            & (w <= hi_grid)
            & (start_grid <= n - w)
            & (~has_hint | (np.abs(start_grid - center) <= radius))
        )
        ratios = np.where(valid, distances / np.maximum(w, m_grid), np.inf)
        minima = np.minimum.reduceat(ratios.min(axis=1), rows)
        tied = ratios == minima[group, None]
        min_dist = np.minimum.reduceat(np.where(tied, distances, 2**30).min(axis=1), rows)
        winners: dict[int, tuple[float, int, int, int]] = {}
        for si, wi in zip(*np.nonzero(tied & (distances == min_dist[group, None])), strict=True):
            idx = int(group[si])
            start = starts[si]
            size = int(wi) + 1
            end = start + size
            posterior = sum(x.confidence for x in decoded[start:end]) / size
            key = (-posterior, abs(size - lengths[si]), start, end)
            if idx not in winners or key < winners[idx]:
                winners[idx] = key
        for idx, (e, *_unused) in enumerate(jobs):
            ratio, distance = float(minima[idx]), int(min_dist[idx])
            neg_post, _, start, end = winners[idx]
            post = -neg_post
            sim = 1.0 - ratio
            factor = 1.0 - cfg.posterior_weight + cfg.posterior_weight * post
            result.append(
                HotwordMatch(
                    e.hotword_id,
                    e.surface,
                    e.language,
                    max(0.0, min(1.0, sim * factor)),
                    sim,
                    distance,
                    ratio,
                    post,
                    start,
                    end,
                    decoded[start].start_step,
                    decoded[end - 1].end_step,
                )
            )
        return result
