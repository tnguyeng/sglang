# SPDX-License-Identifier: Apache-2.0
"""Fused glue kernels around the W4A16 triton_kernels MoE GEMMs.

The two grouped GEMMs of the W4A16 MoE (see ``QuarkW4A4MXFp4MoE._apply_triton_w4a16``)
are surrounded by ~30 tiny PyTorch kernels per layer: the expert-major routing prep
(cast, mask, argsort, scatter_add, index, ...), the clamped SwiGLU-OAI chain, and the
masked top_k reduction. Each is a separate ~4 us launch, so at decode batch sizes they
cost about as much as the GEMMs. Each helper below replaces one such group with one
Triton kernel and produces the same values.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

# The routing kernel is a single program that counting-sorts the (token, expert)
# slots in chunks; that is the right trade for decode / verify batches and too slow
# for a long prefill, where the unfused path is already amortized over big GEMMs.
ROUTE_MAX_SLOTS = 4096


@triton.jit
def _route_kernel(
    ids_ptr,
    weights_ptr,
    combine_ptr,
    gather_ptr,
    gammas_ptr,
    counts_ptr,
    num_slots,
    top_k,
    num_experts,
    CHUNK: tl.constexpr,
    EXPERT_BLOCK: tl.constexpr,
):
    cols = tl.arange(0, EXPERT_BLOCK)

    # Pass 1: tokens per expert. Slots with id -1 (experts on other EP ranks) land in
    # bucket num_experts, which sorts last and gets no GEMM rows.
    counts = tl.zeros([EXPERT_BLOCK], dtype=tl.int32)
    for start in range(0, num_slots, CHUNK):
        offs = start + tl.arange(0, CHUNK)
        in_range = offs < num_slots
        ids = tl.load(ids_ptr + offs, mask=in_range, other=0).to(tl.int32)
        ids = tl.where(ids >= 0, ids, num_experts)
        one_hot = ((ids[:, None] == cols[None, :]) & in_range[:, None]).to(tl.int32)
        counts += tl.sum(one_hot, axis=0)
    tl.store(counts_ptr + cols, counts, mask=cols <= num_experts)

    # Pass 2: stable placement. A slot's row is the start of its expert plus the number
    # of earlier slots routed to the same expert.
    running = tl.cumsum(counts, axis=0) - counts
    for start in range(0, num_slots, CHUNK):
        offs = start + tl.arange(0, CHUNK)
        in_range = offs < num_slots
        ids = tl.load(ids_ptr + offs, mask=in_range, other=0).to(tl.int32)
        ids = tl.where(ids >= 0, ids, num_experts)
        one_hot = ((ids[:, None] == cols[None, :]) & in_range[:, None]).to(tl.int32)
        before = tl.cumsum(one_hot, axis=0) - one_hot
        row = tl.sum(one_hot * (before + running[None, :]), axis=1)
        running += tl.sum(one_hot, axis=0)
        weight = tl.load(weights_ptr + offs, mask=in_range, other=0.0).to(tl.float32)
        tl.store(combine_ptr + row, offs, mask=in_range)
        tl.store(gather_ptr + row, offs // top_k, mask=in_range)
        tl.store(gammas_ptr + row, weight, mask=in_range)


def route_slots(
    topk_ids: torch.Tensor, topk_weights: torch.Tensor, num_experts: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Expert-major routing for triton_kernels' grouped GEMM, in one kernel.

    Equivalent to, for ``flat_ids = where(ids >= 0, ids, num_experts)``::

        combine = argsort(flat_ids, stable=True).int32
        gather = combine // top_k
        gammas = topk_weights.flatten().float()[combine]
        counts = bincount(flat_ids, minlength=num_experts + 1).int32

    Returns ``(combine, gather, gammas, counts)``; ``counts`` has num_experts + 1
    entries. Requires ``topk_ids.numel() <= ROUTE_MAX_SLOTS``.
    """
    num_tokens, top_k = topk_ids.shape
    num_slots = num_tokens * top_k
    assert num_slots <= ROUTE_MAX_SLOTS, num_slots
    device = topk_ids.device
    combine = torch.empty(num_slots, dtype=torch.int32, device=device)
    gather = torch.empty(num_slots, dtype=torch.int32, device=device)
    gammas = torch.empty(num_slots, dtype=torch.float32, device=device)
    expert_block = triton.next_power_of_2(num_experts + 1)
    counts = torch.empty(expert_block, dtype=torch.int32, device=device)
    # Keep the [chunk, expert] one-hot tile at 16K elements.
    chunk = max(16, min(256, 16384 // expert_block))
    _route_kernel[(1,)](
        topk_ids.reshape(-1),
        topk_weights.reshape(-1),
        combine,
        gather,
        gammas,
        counts,
        num_slots,
        top_k,
        num_experts,
        CHUNK=chunk,
        EXPERT_BLOCK=expert_block,
        num_warps=4,
    )
    return combine, gather, gammas, counts[: num_experts + 1]


@triton.jit
def _swiglu_oai_kernel(
    gate_up_ptr,
    out_ptr,
    intermediate_size,
    alpha,
    limit,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < intermediate_size
    base = row * 2 * intermediate_size
    gate = tl.load(gate_up_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(
        gate_up_ptr + base + intermediate_size + offs, mask=mask, other=0.0
    ).to(tl.float32)
    gate = tl.minimum(gate, limit)
    up = tl.minimum(tl.maximum(up, -limit), limit)
    act = gate * tl.sigmoid(alpha * gate) * (up + 1.0)
    tl.store(
        out_ptr + row * intermediate_size + offs,
        act.to(out_ptr.dtype.element_ty),
        mask=mask,
    )


def clamped_swiglu_oai(
    gate_up: torch.Tensor, intermediate_size: int, alpha: float, limit: float
) -> torch.Tensor:
    """Clamped SwiGLU-OAI over split gate/up halves of ``gate_up`` ([rows, 2 * I]),
    in one kernel: ``min(gate, limit) * sigmoid(alpha * gate) * (clamp(up) + 1)``."""
    gate_up = gate_up.view(-1, 2 * intermediate_size)
    out = torch.empty(
        (gate_up.shape[0], intermediate_size),
        dtype=gate_up.dtype,
        device=gate_up.device,
    )
    block = 1024
    grid = (gate_up.shape[0], triton.cdiv(intermediate_size, block))
    _swiglu_oai_kernel[grid](
        gate_up, out, intermediate_size, alpha, limit, BLOCK=block, num_warps=4
    )
    return out


@triton.jit
def _topk_reduce_kernel(
    rows_ptr,
    ids_ptr,
    out_ptr,
    hidden_size,
    TOP_K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < hidden_size
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for j in tl.static_range(TOP_K):
        expert = tl.load(ids_ptr + token * TOP_K + j)
        # Slots on other EP ranks were never written by the GEMM; skip them.
        row = tl.load(
            rows_ptr + (token * TOP_K + j) * hidden_size + offs,
            mask=mask & (expert >= 0),
            other=0.0,
        )
        acc += row.to(tl.float32)
    tl.store(
        out_ptr + token * hidden_size + offs,
        acc.to(out_ptr.dtype.element_ty),
        mask=mask,
    )


def reduce_topk(
    rows: torch.Tensor, topk_ids: torch.Tensor, out_dtype: torch.dtype
) -> torch.Tensor:
    """Sum the top_k GEMM rows of each token, skipping slots with id -1.

    ``rows`` is [num_tokens * top_k, hidden] in slot order (the GEMM's scatter output).
    Equivalent to ``rows.view(T, K, H).masked_fill(ids < 0, 0).sum(1).to(out_dtype)``.
    """
    num_tokens, top_k = topk_ids.shape
    hidden_size = rows.shape[-1]
    out = torch.empty((num_tokens, hidden_size), dtype=out_dtype, device=rows.device)
    block = 1024
    grid = (num_tokens, triton.cdiv(hidden_size, block))
    _topk_reduce_kernel[grid](
        rows.contiguous(),
        topk_ids.contiguous(),
        out,
        hidden_size,
        TOP_K=top_k,
        BLOCK=block,
        num_warps=4,
    )
    return out
