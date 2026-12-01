"""CUDA fused version of the 30-bit integer recurrence used by BatchEdit."""

from __future__ import annotations

from typing import Any

import torch
import triton  # type: ignore[import-not-found]
import triton.language as tl  # type: ignore[import-not-found]


@triton.jit  # type: ignore[untyped-decorator]
def _distances(  # type: ignore[no-untyped-def]
    masks,
    seq,
    slots,
    starts,
    lengths,
    output,
    lanes,
    width,
    classes: tl.constexpr,
    BLOCK: tl.constexpr,
):
    lane = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = lane < lanes
    slot = tl.load(slots + lane, valid, other=0)
    start = tl.load(starts + lane, valid, other=0)
    length = tl.load(lengths + lane, valid, other=1)
    high = 1 << (length - 1)
    mask = (1 << length) - 1
    pos = mask
    neg = tl.full((BLOCK,), 0, tl.int32)
    score = length
    for i in range(width):
        token = tl.load(seq + start + i, valid, other=0)
        eq = tl.load(masks + slot * classes + token, valid, other=0)
        vertical = eq | neg
        horizontal = (((eq & pos) + pos) ^ pos) | eq
        plus = neg | ~(horizontal | pos)
        minus = pos & horizontal
        score += ((plus & high) != 0).to(tl.int32) - ((minus & high) != 0).to(tl.int32)
        tl.store(output + lane * width + i, score, valid)
        plus = (plus << 1) | 1
        neg = plus & vertical
        pos = ((minus << 1) | ~(vertical | plus)) & mask


def cuda_distances(masks: Any, seq: Any, slots: Any, starts: Any, lengths: Any, width: int) -> Any:
    count = slots.numel()
    out = torch.empty((count, width), dtype=torch.int32, device=seq.device)
    _distances[(triton.cdiv(count, 32),)](
        masks, seq, slots, starts, lengths, out, count, width, masks.shape[1], BLOCK=32
    )
    return out
