from __future__ import annotations

import numpy as np


def reshape_and_cache(
    key: np.ndarray,
    value: np.ndarray,
    kv_cache: np.ndarray,
    slot_mapping: np.ndarray,
) -> None:
    """Reference implementation of `reshape_and_cache_bf16_kernel`.

    Args:
        key: [num_tokens, num_kv_heads, head_dim]
        value: [num_tokens, num_kv_heads, head_dim]
        kv_cache: [num_blocks, 2, page_size, num_kv_heads, head_dim]
        slot_mapping: [num_tokens] physical slot index (`< 0` skipped as padding)
    """
    page_size = kv_cache.shape[2]
    for tok_idx, slot in enumerate(slot_mapping):
        if int(slot) < 0:
            continue
        block_idx = int(slot) // page_size
        page_offset = int(slot) % page_size
        kv_cache[block_idx, 0, page_offset] = key[tok_idx]
        kv_cache[block_idx, 1, page_offset] = value[tok_idx]


def rmsnorm_rope(
    x: np.ndarray,
    weight: np.ndarray,
    cos_sin_table: np.ndarray,
    positions: np.ndarray,
    num_heads: int,
    head_dim: int,
    rotary_dim: int,
    eps: float = 1e-6,
) -> np.ndarray:
    """Reference implementation of `fused_rmsnorm_rope_bf16_kernel`."""
    x_f32 = x.astype(np.float32)
    rms = np.sqrt(np.mean(x_f32 * x_f32, axis=-1, keepdims=True) + eps)
    normed = (x_f32 / rms) * weight.astype(np.float32)
    normed = normed.reshape(x.shape[0], num_heads, head_dim)

    half = rotary_dim // 2
    cs = cos_sin_table[positions]  # [num_tokens, rotary_dim]
    cos = cs[:, None, :half]
    sin = cs[:, None, half:rotary_dim]

    x0 = normed[:, :, :half]
    x1 = normed[:, :, half:rotary_dim]
    out = normed.copy()
    out[:, :, :half] = x0 * cos - x1 * sin
    out[:, :, half:rotary_dim] = x1 * cos + x0 * sin
    return out.reshape(x.shape[0], num_heads * head_dim).astype(x.dtype)


def paged_gqa_attention(
    query: np.ndarray,
    kv_cache: np.ndarray,
    block_tables: list[list[int]],
    context_lens: list[int],
    query_lens: list[int],
    scale: float | None = None,
) -> np.ndarray:
    """Causal Grouped-Query Attention reading directly from non-contiguous KV pages.

    Supports mixed batches combining single-token decode requests (`q_len == 1`)
    and chunked prefill slices (`1 < q_len <= context_len`), where the query slice
    corresponds to the trailing `q_len` positions of each sequence's `context_len`.
    """
    total_q, num_q_heads, head_dim = query.shape
    num_kv_heads = kv_cache.shape[3]
    page_size = kv_cache.shape[2]
    if num_q_heads % num_kv_heads != 0:
        raise ValueError("num_q_heads must be divisible by num_kv_heads")
    if sum(query_lens) != total_q:
        raise ValueError("sum(query_lens) must equal query.shape[0]")

    group_size = num_q_heads // num_kv_heads
    sm_scale = (1.0 / np.sqrt(head_dim)) if scale is None else scale
    outputs = np.zeros_like(query, dtype=np.float32)

    q_cursor = 0
    for blocks, ctx_len, q_len in zip(block_tables, context_lens, query_lens):
        q_slice = query[q_cursor : q_cursor + q_len].astype(np.float32)
        k_tokens = np.empty((ctx_len, num_kv_heads, head_dim), dtype=np.float32)
        v_tokens = np.empty((ctx_len, num_kv_heads, head_dim), dtype=np.float32)

        for pos in range(ctx_len):
            blk_id = blocks[pos // page_size]
            off = pos % page_size
            k_tokens[pos] = kv_cache[blk_id, 0, off]
            v_tokens[pos] = kv_cache[blk_id, 1, off]

        if group_size > 1:
            k_exp = np.repeat(k_tokens, group_size, axis=1)
            v_exp = np.repeat(v_tokens, group_size, axis=1)
        else:
            k_exp = k_tokens
            v_exp = v_tokens

        # [num_q_heads, q_len, ctx_len]
        scores = np.einsum("qhd,khd->hqk", q_slice, k_exp) * sm_scale
        q_positions = np.arange(ctx_len - q_len, ctx_len)[:, None]
        k_positions = np.arange(ctx_len)[None, :]
        causal_mask = k_positions > q_positions
        scores[:, causal_mask] = -1e9

        scores_max = np.max(scores, axis=-1, keepdims=True)
        probs = np.exp(scores - scores_max)
        probs /= np.sum(probs, axis=-1, keepdims=True)

        out_seq = np.einsum("hqk,khd->qhd", probs, v_exp)
        outputs[q_cursor : q_cursor + q_len] = out_seq
        q_cursor += q_len

    return outputs.astype(query.dtype)
