# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""fp8_ds_mla sparse MLA attention for SM12x (RTX Blackwell sm_120, GB10 sm_121).

v2 Hybrid Engine (4x DGX Spark campaign):
  * Decode / small-M path: optimized Triton kernel
      - loads [BLOCK_N, 4] fp32 scales (cuts 63.5 KB regs vs [BLOCK_N, 512])
      - skips empty all-(-1) BLOCK_N blocks
      - 3D split-KV grid (zero q.repeat_interleave, zero F.pad)
      - eviction_policy="evict_first" on streaming KV reads
      - exp2 softmax + natural-log LSE conversion
      - fused single-launch Triton split reduction
  * Prefill / high-M path: native FlashInfer CUDA SparseMLASm120Wrapper
      - up to 4.0x faster DCP=1 prefill, 29.2x faster compacted DCP=4 prefill,
        4.0x faster c=4 decode, CUDA-graph safe, lse_scale=ln(2) exact match.

Contract (that of `flash_mla_with_kvcache` with `indices`):
  q        bf16  [b, s, h, 576]   512 NoPE + 64 RoPE
  k_cache  uint8 [pages, page, 1, 656], any page stride
  indices  int32 [b, s, topk]     page * page_size + offset, -1 invalid
  returns  bf16 [b, s, h, 512], fp32 natural-log LSE [b, h, s]
Empty rows give (0, -inf).
"""

import math
import os

import torch

from vllm.triton_utils import tl, triton

NOPE_DIM = 512
ROPE_DIM = 64
ENTRY_BYTES = 656  # 512 fp8_e4m3 | 4 fp32 scales | 64 bf16

_HEAD_BLOCK = 16
_BLOCK_N = 32
_LOG2E = 1.4426950408889634
_LN2 = math.log(2.0)

_SPLITS = int(os.environ.get("VLLM_SM12X_SPARSE_MLA_SPLITS", "8"))
_SPLIT_MAX_ROWS = 32
_USE_FLASHINFER = os.environ.get("VLLM_SM12X_USE_FLASHINFER", "1") == "1"
_FI_MIN_TOKENS = int(os.environ.get("VLLM_SM12X_FI_MIN_TOKENS", "16"))
_FI_MAX_CHUNK = int(os.environ.get("VLLM_SM12X_FI_MAX_CHUNK", "4096"))

_FI_WRAPPERS: dict[tuple[int, int, int], object] = {}


def _get_fi_wrapper(device: torch.device, max_tokens: int, max_heads: int):
    dev_idx = device.index if device.index is not None else 0
    cap_t = max(2048, ((max_tokens + 2047) // 2048) * 2048)
    cap_t = min(cap_t, _FI_MAX_CHUNK)
    cap_h = max(16, ((max_heads + 15) // 16) * 16)
    key = (dev_idx, cap_t, cap_h)
    w = _FI_WRAPPERS.get(key)
    if w is None:
        import flashinfer.mla as fi_mla

        w = fi_mla.SparseMLASm120Wrapper(
            max_num_tokens=cap_t,
            max_num_heads=cap_h,
            d_v=NOPE_DIM,
            kv_scale_format="arbitrary_fp32",
            kv_cache_format="fp8",
            device=device,
        )
        _FI_WRAPPERS[key] = w
    return w


@triton.jit
def _fp8_sparse_mla_v2_kernel(
    q_ptr,
    cache_ptr,
    indices_ptr,
    out_ptr,
    lse_ptr,
    stride_q_t,
    stride_q_h,
    stride_page,
    stride_row,
    stride_idx_t,
    total_slots,
    num_candidates,
    split_width,
    scale_log2,
    NUM_HEADS: tl.constexpr,
    PAGE: tl.constexpr,
    HEAD_BLOCK: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    hb = tl.program_id(1)
    sp = tl.program_id(2)
    heads = hb * HEAD_BLOCK + tl.arange(0, HEAD_BLOCK)
    head_mask = heads < NUM_HEADS
    nope = tl.arange(0, 512)
    rope = tl.arange(0, 64)
    sc_idx = tl.arange(0, 4)

    q_rows = q_ptr + token * stride_q_t + heads[:, None] * stride_q_h
    q_nope = tl.load(q_rows + nope[None, :], mask=head_mask[:, None], other=0.0)
    q_rope = tl.load(q_rows + 512 + rope[None, :], mask=head_mask[:, None], other=0.0)

    run_max = tl.full((HEAD_BLOCK,), float("-inf"), tl.float32)
    run_sum = tl.zeros((HEAD_BLOCK,), tl.float32)
    run_acc = tl.zeros((HEAD_BLOCK, 512), tl.float32)

    start = sp * split_width
    end = tl.minimum(start + split_width, num_candidates)
    base_cols = tl.arange(0, BLOCK_N)
    for first in range(start, end, BLOCK_N):
        cols = first + base_cols
        slot = tl.load(
            indices_ptr + token * stride_idx_t + cols,
            mask=cols < end,
            other=-1,
        )
        live = (slot >= 0) & (slot < total_slots)
        if tl.max(live.to(tl.int32), axis=0) != 0:
            safe = tl.where(live, slot, 0)
            page = safe // PAGE
            row = safe - page * PAGE
            offset = page.to(tl.int64) * stride_page + row.to(tl.int64) * stride_row
            rows = cache_ptr + offset[:, None]
            live_rows = live[:, None]

            codes = tl.load(
                rows + nope[None, :],
                mask=live_rows,
                other=0,
                eviction_policy="evict_first",
            )
            vals = codes.to(tl.float8e4nv, bitcast=True).to(tl.float32)
            scale_ptr = (rows + 512).to(tl.pointer_type(tl.float32))
            scales4 = tl.load(
                scale_ptr + sc_idx[None, :],
                mask=live_rows,
                other=0.0,
                eviction_policy="evict_first",
            )
            k_nope = (
                (vals.reshape(BLOCK_N, 4, 128) * scales4[:, :, None])
                .reshape(BLOCK_N, 512)
                .to(tl.bfloat16)
            )
            rope_ptr = (rows + 528).to(tl.pointer_type(tl.bfloat16))
            k_rope = tl.load(
                rope_ptr + rope[None, :],
                mask=live_rows,
                other=0.0,
                eviction_policy="evict_first",
            )

            scores = tl.dot(q_nope, tl.trans(k_nope)) + tl.dot(q_rope, tl.trans(k_rope))
            scores = tl.where(live[None, :], scores * scale_log2, float("-inf"))

            new_max = tl.maximum(run_max, tl.max(scores, axis=1))
            ref = tl.where(new_max == float("-inf"), 0.0, new_max)
            decay = tl.math.exp2(run_max - ref)
            p = tl.math.exp2(scores - ref[:, None]).to(tl.bfloat16)
            run_acc = run_acc * decay[:, None] + tl.dot(p, k_nope)
            run_sum = run_sum * decay + tl.sum(p.to(tl.float32), axis=1)
            run_max = new_max

    seen = run_sum > 0.0
    denom = tl.where(seen, run_sum, 1.0)
    lse = tl.where(seen, (tl.math.log2(denom) + run_max) * 0.6931471805599453, float("-inf"))
    values = (run_acc / denom[:, None]).to(tl.bfloat16)
    row_out = (token * NUM_SPLITS + sp) * NUM_HEADS + heads
    tl.store(lse_ptr + row_out, lse, mask=head_mask)
    tl.store(
        out_ptr + row_out[:, None] * 512 + nope[None, :],
        values,
        mask=head_mask[:, None],
    )


@triton.jit
def _merge_splits_kernel(
    part_out_ptr,
    part_lse_ptr,
    out_ptr,
    lse_ptr,
    NUM_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    sp = tl.arange(0, NUM_SPLITS)
    lse_off = (token * NUM_SPLITS + sp) * NUM_HEADS + head
    lses = tl.load(part_lse_ptr + lse_off)
    top = tl.max(lses, axis=0)
    seen = top > float("-inf")
    ref = tl.where(seen, top, 0.0)
    w = tl.exp(lses - ref)
    denom = tl.where(seen, tl.sum(w, axis=0), 1.0)
    w = w / denom
    total_lse = tl.where(seen, tl.log(denom) + ref, float("-inf"))
    tl.store(lse_ptr + token * NUM_HEADS + head, total_lse)

    d = tl.arange(0, 512)
    acc = tl.zeros((512,), tl.float32)
    for i in range(NUM_SPLITS):
        wi = tl.sum(tl.where(sp == i, w, 0.0), axis=0)
        v = tl.load(
            part_out_ptr + ((token * NUM_SPLITS + i) * NUM_HEADS + head) * 512 + d
        ).to(tl.float32)
        acc += wi * v
    tl.store(out_ptr + (token * NUM_HEADS + head) * 512 + d, acc.to(tl.bfloat16))


def _attend_triton_v2(
    q: torch.Tensor,
    cache: torch.Tensor,
    rows: torch.Tensor,
    scale: float,
    splits: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    tokens, heads, _ = q.shape
    topk = rows.shape[1]
    out = torch.empty((tokens, heads, NOPE_DIM), dtype=q.dtype, device=q.device)
    lse = torch.empty((tokens, heads), dtype=torch.float32, device=q.device)
    if not tokens:
        return out, lse
    scale_log2 = float(scale * _LOG2E)
    head_blocks = triton.cdiv(heads, _HEAD_BLOCK)
    if splits > 1 and tokens <= _SPLIT_MAX_ROWS and topk > _BLOCK_N:
        # Adaptive split cap when batch already saturates SMs
        width = -(-topk // (splits * _BLOCK_N)) * _BLOCK_N
        n = -(-topk // width)
        # Ensure power-of-two friendly / clean NUM_SPLITS? _merge_splits_kernel uses tl.arange(0, NUM_SPLITS)
        # Triton requires tl.arange size to be a power of 2!
        if n & (n - 1):
            p2 = 1 << (n - 1).bit_length()
            width = -(-topk // (p2 * _BLOCK_N)) * _BLOCK_N
            n = p2
        if n > 1 and width > 0:
            p_out = torch.empty((tokens, n, heads, NOPE_DIM), dtype=q.dtype, device=q.device)
            p_lse = torch.empty((tokens, n, heads), dtype=torch.float32, device=q.device)
            _fp8_sparse_mla_v2_kernel[(tokens, head_blocks, n)](
                q,
                cache,
                rows,
                p_out,
                p_lse,
                q.stride(0),
                q.stride(1),
                cache.stride(0),
                cache.stride(1),
                rows.stride(0),
                cache.shape[0] * cache.shape[1],
                topk,
                width,
                scale_log2,
                NUM_HEADS=heads,
                PAGE=cache.shape[1],
                HEAD_BLOCK=_HEAD_BLOCK,
                BLOCK_N=_BLOCK_N,
                NUM_SPLITS=n,
                num_warps=4,
                num_stages=1,
            )
            _merge_splits_kernel[(tokens, heads)](
                p_out,
                p_lse,
                out,
                lse,
                NUM_HEADS=heads,
                NUM_SPLITS=n,
                num_warps=4,
            )
            return out, lse
    _fp8_sparse_mla_v2_kernel[(tokens, head_blocks, 1)](
        q,
        cache,
        rows,
        out,
        lse,
        q.stride(0),
        q.stride(1),
        cache.stride(0),
        cache.stride(1),
        rows.stride(0),
        cache.shape[0] * cache.shape[1],
        topk,
        topk,
        scale_log2,
        NUM_HEADS=heads,
        PAGE=cache.shape[1],
        HEAD_BLOCK=_HEAD_BLOCK,
        BLOCK_N=_BLOCK_N,
        NUM_SPLITS=1,
        num_warps=4,
        num_stages=1,
    )
    return out, lse


def _attend_flashinfer(
    q: torch.Tensor,
    cache: torch.Tensor,
    rows: torch.Tensor,
    scale: float,
    topk_len_per_row: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    tokens, heads, _ = q.shape
    out = torch.empty((tokens, heads, NOPE_DIM), dtype=q.dtype, device=q.device)
    lse = torch.empty((tokens, heads), dtype=torch.float32, device=q.device)
    if not tokens:
        return out, lse
    w = _get_fi_wrapper(q.device, tokens, heads)
    if tokens <= _FI_MAX_CHUNK:
        w.run(
            q,
            cache,
            rows,
            out,
            float(scale),
            topk_length=topk_len_per_row,
            out_lse=lse,
            return_lse=True,
            lse_scale=_LN2,
        )
    else:
        for start in range(0, tokens, _FI_MAX_CHUNK):
            end = min(tokens, start + _FI_MAX_CHUNK)
            tl_slice = None if topk_len_per_row is None else topk_len_per_row[start:end]
            w.run(
                q[start:end],
                cache,
                rows[start:end],
                out[start:end],
                float(scale),
                topk_length=tl_slice,
                out_lse=lse[start:end],
                return_lse=True,
                lse_scale=_LN2,
            )
    return out, lse


def flash_mla_with_kvcache_sm12x(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    indices: torch.Tensor,
    softmax_scale: float,
    topk_length: torch.Tensor | None = None,
    splits: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if q.dim() != 4 or q.shape[-1] != NOPE_DIM + ROPE_DIM or q.dtype != torch.bfloat16:
        raise ValueError(f"expected bf16 q [b, s, h, 576], got {q.dtype} {q.shape}")
    if (
        k_cache.dim() != 4
        or k_cache.shape[2] != 1
        or k_cache.shape[3] not in (ENTRY_BYTES, 352)
        or k_cache.dtype != torch.uint8
        or k_cache.stride(-1) != 1
    ):
        raise ValueError(
            "SM12x sparse MLA reads 656B fp8_ds_mla or 352B nvfp4_ds_mla, got "
            f"{k_cache.dtype} {tuple(k_cache.shape)}"
        )
    if k_cache.stride(0) % 4 or k_cache.stride(1) % 4 or k_cache.storage_offset() % 4:
        raise ValueError("ds_mla rows must be 4-byte aligned")

    b, s, h, _ = q.shape
    t = b * s
    topk = indices.shape[-1]
    if indices.shape != (b, s, topk) or indices.dtype != torch.int32:
        raise ValueError(f"expected int32 indices [{b}, {s}, topk]")

    q2 = (q if q.stride(-1) == 1 else q.contiguous()).reshape(t, h, NOPE_DIM + ROPE_DIM)
    cache = k_cache.squeeze(2)
    rows = indices.reshape(t, topk)
    if rows.stride(-1) != 1:
        rows = rows.contiguous()

    # Dispatch 352-byte nvfp4_ds_mla to native SM121 Blackwell PTX Triton v2 (hoisted scales + direct topk_length)!
    if k_cache.shape[3] == 352:
        from vllm.v1.attention.ops.sm12x_nvfp4_mla import _nvfp4_sparse_mla_kernel

        has_tl = False
        tl_vec: torch.Tensor = rows
        if topk_length is not None:
            if topk_length.numel() == t:
                tl_vec = topk_length.reshape(t).to(torch.int32).contiguous()
                has_tl = True
            elif topk_length.numel() == b:
                tl_vec = topk_length.reshape(b, 1).expand(b, s).reshape(t).to(torch.int32).contiguous()
                has_tl = True
            else:
                cols = torch.arange(topk, device=indices.device)
                rows = torch.where(
                    cols < topk_length.view(b, 1, 1), indices, -1
                ).reshape(t, topk)
        out = torch.empty((t, h, NOPE_DIM), dtype=q.dtype, device=q.device)
        lse = torch.empty((t, h), dtype=torch.float32, device=q.device)
        if t:
            scale_log2 = float(softmax_scale * _LOG2E)
            hb = triton.cdiv(h, _HEAD_BLOCK)
            if splits is not None:
                n = splits
                bn = 32 if t == 1 else 64
                nw = 4 if bn == 32 else 8
            elif t == 1:
                bn, nw, n = 32, 4, 16
            elif has_tl and h > 16 and t <= 8:
                bn, nw, n = 32, 4, 8
            elif t <= 16:
                bn, nw, n = 64, 8, 8
            elif t <= 32:
                bn, nw, n = 64, 8, 4
            elif t <= 64:
                bn, nw, n = 64, 8, 2
            else:
                bn, nw, n = 64, 8, 1
            if n > 1 and topk > bn:
                width = -(-topk // (n * bn)) * bn
                n = -(-topk // width)
                if n & (n - 1):
                    p2 = 1 << (n - 1).bit_length()
                    width = -(-topk // (p2 * bn)) * bn
                    n = p2
                p_out = torch.empty((t, n, h, NOPE_DIM), dtype=q.dtype, device=q.device)
                p_lse = torch.empty((t, n, h), dtype=torch.float32, device=q.device)
                _nvfp4_sparse_mla_kernel[(t, hb, n)](
                    q2, cache, rows, tl_vec, p_out, p_lse,
                    q2.stride(0), q2.stride(1), cache.stride(0), cache.stride(1), rows.stride(0),
                    cache.shape[0] * cache.shape[1], topk, width, scale_log2,
                    NUM_HEADS=h, PAGE=cache.shape[1], HEAD_BLOCK=_HEAD_BLOCK, BLOCK_N=bn, NUM_SPLITS=n,
                    HAS_TOPK_LEN=has_tl, num_warps=nw, num_stages=1,
                )
                _merge_splits_kernel[(t, h)](p_out, p_lse, out, lse, NUM_HEADS=h, NUM_SPLITS=n, num_warps=4)
            else:
                _nvfp4_sparse_mla_kernel[(t, hb, 1)](
                    q2, cache, rows, tl_vec, out, lse,
                    q2.stride(0), q2.stride(1), cache.stride(0), cache.stride(1), rows.stride(0),
                    cache.shape[0] * cache.shape[1], topk, topk, scale_log2,
                    NUM_HEADS=h, PAGE=cache.shape[1], HEAD_BLOCK=_HEAD_BLOCK, BLOCK_N=bn, NUM_SPLITS=1,
                    HAS_TOPK_LEN=has_tl, num_warps=nw, num_stages=1,
                )
        return out.view(b, s, h, NOPE_DIM), lse.view(b, s, h).transpose(1, 2)

    # Check if FlashInfer SM120 CUDA path is eligible and faster for this shape
    fi_contig = (
        cache.shape[1] == 64
        and cache.stride(1) == ENTRY_BYTES
        and cache.stride(0) == 64 * ENTRY_BYTES
        and cache.stride(2) == 1
    )
    use_fi = (
        _USE_FLASHINFER
        and fi_contig
        and t > 0
        and h <= 64
        and topk in (128, 512, 1024, 2048)
        and (
            t >= _FI_MIN_TOKENS
            and not (h == 32 and t <= 32)
            or (h == 64 and topk_length is not None)
        )
    )
    if use_fi:
        tl_rows: torch.Tensor | None = None
        if topk_length is not None:
            if topk_length.numel() == t:
                tl_rows = topk_length.reshape(t).to(torch.int32).contiguous()
            elif topk_length.numel() == b:
                tl_rows = topk_length.reshape(b, 1).expand(b, s).reshape(t).to(torch.int32).contiguous()
        out, lse = _attend_flashinfer(q2, cache, rows, softmax_scale, tl_rows)
    else:
        if topk_length is not None:
            cols = torch.arange(topk, device=indices.device)
            if topk_length.numel() == t:
                rows = torch.where(cols < topk_length.view(t, 1), rows, -1)
            else:
                rows = torch.where(
                    cols < topk_length.view(b, 1, 1), indices, -1
                ).reshape(t, topk)
        n = _SPLITS if splits is None else splits
        out, lse = _attend_triton_v2(q2, cache, rows, softmax_scale, n)

    return out.view(b, s, h, NOPE_DIM), lse.view(b, s, h).transpose(1, 2)
