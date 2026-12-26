# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM12x (GB10 sm_121 / RTX Blackwell sm_120) Triton + inline PTX
nvfp4_ds_mla KV cache store and sparse MLA attention kernels.

Layout (352 bytes/token/layer, matching vLLM/FlashMLA nvfp4_ds_mla):
  [  0..255]  512 e2m1 NoPE values packed 2/byte (low nibble = even elem)
  [256..319]   64 float8_e4m3fn RoPE values (unscaled)
  [320..351]   32 float8_e4m3fn NoPE group-16 scales (perm: 8*(s&3)+(s>>2))

Using native Blackwell PTX:
  - Store: cvt.rn.satfinite.e2m1x2.f32
  - Load : cvt.rn.f16x2.e2m1x2 + cvt.rn.f16x2.e4m3x2 + mul.rn.f16x2
  (e2m1 * e4m3 is exact in fp16 on Blackwell!)
"""

import math

import torch

from vllm.triton_utils import tl, triton

NOPE_DIM = 512
ROPE_DIM = 64
NVFP4_ENTRY_BYTES = 352
_HEAD_BLOCK = 16
_BLOCK_N = 32
_LOG2E = 1.4426950408889634


@triton.jit
def _f32x2_to_e2m1x2(a, b):
    # Packs two f32 values into one byte (low nibble = a, high nibble = b)
    return tl.inline_asm_elementwise(
        asm="""
        {
            .reg .b8 q;
            cvt.rn.satfinite.e2m1x2.f32 q, $2, $1;
            mov.b32 $0, {q, 0, 0, 0};
        }
        """,
        constraints="=r,r,r",
        args=[a.to(tl.float32), b.to(tl.float32)],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _e4m3_to_f16x2(sf_u8):
    # Convert one float8_e4m3fn scale byte (low 8 bits of uint32) to packed (sf_f16, sf_f16).
    return tl.inline_asm_elementwise(
        asm="""
        {
            .reg .b16 sf16, dummy;
            .reg .b32 sf2;
            prmt.b32 sf2, $1, 0, 0x0000;
            mov.b32 {sf16, dummy}, sf2;
            cvt.rn.f16x2.e4m3x2 $0, sf16;
        }
        """,
        constraints="=r,r",
        args=[sf_u8],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _unpack_e2m1x2_mul_f16x2(packed_u8, sf_f16x2):
    # Unpack an e2m1x2 byte (low 8 bits of uint32) and multiply by hoisted (sf_f16, sf_f16).
    return tl.inline_asm_elementwise(
        asm="""
        {
            .reg .b8 b0, b1, b2, b3;
            .reg .b32 v2;
            mov.b32 {b0, b1, b2, b3}, $1;
            cvt.rn.f16x2.e2m1x2 v2, b0;
            mul.rn.f16x2 $0, v2, $2;
        }
        """,
        constraints="=r,r,r",
        args=[packed_u8, sf_f16x2],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _store_nvfp4_ds_mla_kernel(
    kv_c_ptr,
    k_pe_ptr,
    cache_ptr,
    slot_ptr,
    stride_kvc_t,
    stride_kpe_t,
    stride_page,
    stride_row,
    num_tokens,
    PAGE: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    if tok >= num_tokens:
        return
    slot = tl.load(slot_ptr + tok).to(tl.int64)
    if slot < 0:
        return
    page = slot // PAGE
    row = slot - page * PAGE
    dst = cache_ptr + page * stride_page + row * stride_row

    # 1. NoPE: 512 elements = 32 groups of 16 (single-pass even/odd load!)
    g = tl.arange(0, 32)
    p_idx = tl.arange(0, 8)
    base_e = kv_c_ptr + tok * stride_kvc_t + g[:, None] * 16 + p_idx[None, :] * 2
    vals_e = tl.load(base_e).to(tl.float32)
    vals_o = tl.load(base_e + 1).to(tl.float32)
    amax = tl.maximum(
        tl.max(tl.abs(vals_e), axis=1),
        tl.max(tl.abs(vals_o), axis=1),
    )
    # NVFP4 E2M1 max representable = 6.0; scale in e4m3fn
    raw_sf = tl.maximum(amax * (1.0 / 6.0), 1.0 / 512.0)
    sf_e4m3 = tl.minimum(raw_sf, 448.0).to(tl.float8e4nv)
    # Use the quantized scale for division so dequant matches exactly!
    sf_q = sf_e4m3.to(tl.float32)
    inv_sf = tl.where(sf_q > 0.0, 1.0 / sf_q, 0.0)

    # Store 32 scale bytes permuted: 8 * (s & 3) + (s >> 2)
    sf_perm = 8 * (g & 3) + (g >> 2)
    tl.store(dst + 320 + sf_perm, sf_e4m3.to(tl.uint8, bitcast=True))

    # Pack even/odd pairs -> 256 bytes at [0..255]
    packed = _f32x2_to_e2m1x2(vals_e * inv_sf[:, None], vals_o * inv_sf[:, None]).to(tl.uint8)
    tl.store(dst + g[:, None] * 8 + p_idx[None, :], packed)

    # 2. RoPE: 64 unscaled e4m3fn bytes at [256..319]
    r = tl.arange(0, 64)
    rope = tl.load(k_pe_ptr + tok * stride_kpe_t + r).to(tl.float32)
    rope_q = tl.minimum(tl.maximum(rope, -448.0), 448.0).to(tl.float8e4nv)
    tl.store(dst + 256 + r, rope_q.to(tl.uint8, bitcast=True))


def triton_store_nvfp4_ds_mla(
    kv_c: torch.Tensor,
    k_pe: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> None:
    """Store bf16 kv_c [T, 512] and k_pe [T, 64] into paged uint8 nvfp4_ds_mla cache [pages, page, (1,) 352]."""
    num_tokens = kv_c.shape[0]
    if num_tokens == 0:
        return
    cache = kv_cache.squeeze(2) if kv_cache.dim() == 4 else kv_cache
    _store_nvfp4_ds_mla_kernel[(num_tokens,)](
        kv_c,
        k_pe,
        cache,
        slot_mapping,
        kv_c.stride(0),
        k_pe.stride(0),
        cache.stride(0),
        cache.stride(1),
        num_tokens,
        PAGE=cache.shape[1],
        num_warps=4,
    )


@triton.jit
def _nvfp4_sparse_mla_kernel(
    q_ptr,
    cache_ptr,
    indices_ptr,
    topk_len_ptr,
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
    HAS_TOPK_LEN: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    hb = tl.program_id(1)
    sp = tl.program_id(2)
    heads = hb * HEAD_BLOCK + tl.arange(0, HEAD_BLOCK)
    head_mask = heads < NUM_HEADS
    nope = tl.arange(0, 512)
    rope = tl.arange(0, 64)
    byte_idx = tl.arange(0, 256)
    grp_idx = tl.arange(0, 32)
    sf_perm = 8 * (grp_idx & 3) + (grp_idx >> 2)

    q_rows = q_ptr + token * stride_q_t + heads[:, None] * stride_q_h
    q_nope = tl.load(q_rows + nope[None, :], mask=head_mask[:, None], other=0.0).to(tl.float16)
    q_rope = tl.load(q_rows + 512 + rope[None, :], mask=head_mask[:, None], other=0.0).to(tl.float16)

    run_max = tl.full((HEAD_BLOCK,), float("-inf"), tl.float32)
    run_sum = tl.zeros((HEAD_BLOCK,), tl.float32)
    run_acc = tl.zeros((HEAD_BLOCK, 512), tl.float32)

    start = sp * split_width
    limit = num_candidates
    if HAS_TOPK_LEN:
        row_len = tl.load(topk_len_ptr + token)
        limit = tl.minimum(limit, tl.maximum(row_len, 0))
    end = tl.minimum(start + split_width, limit)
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

            # Load 256 packed e2m1 bytes + 32 permuted e4m3 scale bytes; hoist scale cvt 8x!
            packed = tl.load(rows + byte_idx[None, :], mask=live_rows, other=0, eviction_policy="evict_first").to(tl.uint32)
            scales32 = tl.load(rows + 320 + sf_perm[None, :], mask=live_rows, other=0, eviction_policy="evict_first").to(tl.uint32)
            sf32_f16x2 = _e4m3_to_f16x2(scales32)
            sf256_f16x2 = tl.reshape(tl.broadcast_to(sf32_f16x2[:, :, None], (BLOCK_N, 32, 8)), (BLOCK_N, 256))
            f16x2 = _unpack_e2m1x2_mul_f16x2(packed, sf256_f16x2)
            lo = (f16x2 & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True)
            hi = (f16x2 >> 16).to(tl.uint16).to(tl.float16, bitcast=True)
            k_nope = tl.reshape(tl.join(lo, hi), (BLOCK_N, 512))

            rope_u8 = tl.load(rows + 256 + rope[None, :], mask=live_rows, other=0, eviction_policy="evict_first")
            k_rope = rope_u8.to(tl.float8e4nv, bitcast=True).to(tl.float16)

            scores = tl.dot(q_nope, tl.trans(k_nope)) + tl.dot(q_rope, tl.trans(k_rope))
            scores = tl.where(live[None, :], scores * scale_log2, float("-inf"))

            new_max = tl.maximum(run_max, tl.max(scores, axis=1))
            ref = tl.where(new_max == float("-inf"), 0.0, new_max)
            decay = tl.math.exp2(run_max - ref)
            p = tl.math.exp2(scores - ref[:, None]).to(tl.float16)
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
