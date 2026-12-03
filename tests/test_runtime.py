from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from radix_kv import (
    ContinuousBatchScheduler,
    DisaggregatedPDSimulator,
    RadixKVCache,
    SequenceRequest,
    paged_gqa_attention,
    reshape_and_cache,
    rmsnorm_rope,
)


class RadixKVCacheTest(unittest.TestCase):
    def test_page_alignment_and_lru_eviction(self) -> None:
        cache = RadixKVCache(num_blocks=6, page_size=4)
        blks_a = cache.allocate_blocks(2)
        h_a, red = cache.cache_finished_prefix([1, 2, 3, 4, 5, 6, 7, 8, 9], blks_a)
        self.assertEqual(red, [])
        cache.release(h_a)
        self.assertEqual(cache.num_evictable_blocks, 2)

        # 7 tokens -> 1 full page (4 tokens), 3 tokens lost to page boundary.
        match = cache.match_prefix([1, 2, 3, 4, 5, 6, 7])
        self.assertEqual(match.matched_tokens, 4)
        self.assertEqual(match.block_ids, [blks_a[0]])

        # Allocate 5 more blocks -> consumes 4 free blocks + evicts unlocked leaf blks_a[1],
        # while blks_a[0] remains pinned by `match.handle`.
        extra = cache.allocate_blocks(5, protected_node=match.handle)
        self.assertEqual(len(extra), 5)
        self.assertIn(blks_a[1], extra)
        self.assertNotIn(blks_a[0], extra)

        cache.free_unshared_blocks(extra)
        cache.release(match.handle)

    def test_cpp17_header_matches_invariants(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        cpp_test = repo_root / "tests" / "test_cpp_radix.cpp"
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "test_cpp_radix"
            subprocess.run(
                ["c++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", str(cpp_test), "-o", str(exe)],
                check=True,
            )
            res = subprocess.run([str(exe)], check=True, capture_output=True, text=True)
            self.assertIn("passed", res.stdout)


class PagedAttentionAndKernelRefTest(unittest.TestCase):
    def test_paged_gqa_matches_dense_causal_attention(self) -> None:
        rng = np.random.default_rng(42)
        num_q_heads, num_kv_heads, head_dim, page_size = 8, 2, 16, 4
        kv_cache = np.zeros((16, 2, page_size, num_kv_heads, head_dim), dtype=np.float32)

        # Seq 0: context_len=7, decode step (q_len=1) using reversed physical pages [9, 3]
        # Seq 1: context_len=6, chunked prefill tail (q_len=3) using pages [11, 1]
        block_tables = [[9, 3], [11, 1]]
        ctx_lens = [7, 6]
        q_lens = [1, 3]

        dense_outs = []
        queries = []
        for blocks, ctx_len, q_len in zip(block_tables, ctx_lens, q_lens):
            k_full = rng.standard_normal((ctx_len, num_kv_heads, head_dim)).astype(np.float32)
            v_full = rng.standard_normal((ctx_len, num_kv_heads, head_dim)).astype(np.float32)
            slots = np.array(
                [blocks[pos // page_size] * page_size + (pos % page_size) for pos in range(ctx_len)],
                dtype=np.int32,
            )
            reshape_and_cache(k_full, v_full, kv_cache, slots)

            q = rng.standard_normal((q_len, num_q_heads, head_dim)).astype(np.float32)
            queries.append(q)

            k_rep = np.repeat(k_full, num_q_heads // num_kv_heads, axis=1)
            v_rep = np.repeat(v_full, num_q_heads // num_kv_heads, axis=1)
            scores = np.einsum("qhd,khd->hqk", q, k_rep) / np.sqrt(head_dim)
            for qi in range(q_len):
                abs_pos = ctx_len - q_len + qi
                scores[:, qi, abs_pos + 1 :] = -1e9
            probs = np.exp(scores - scores.max(axis=-1, keepdims=True))
            probs /= probs.sum(axis=-1, keepdims=True)
            dense_outs.append(np.einsum("hqk,khd->qhd", probs, v_rep))

        q_cat = np.concatenate(queries, axis=0)
        dense_cat = np.concatenate(dense_outs, axis=0)
        paged_out = paged_gqa_attention(q_cat, kv_cache, block_tables, ctx_lens, q_lens)
        np.testing.assert_allclose(paged_out, dense_cat, rtol=1e-5, atol=1e-6)

    def test_rmsnorm_rope_preserves_norm_on_rotary_subspace(self) -> None:
        rng = np.random.default_rng(7)
        num_tokens, num_heads, head_dim, rotary_dim = 5, 4, 16, 12
        hidden = num_heads * head_dim
        x = rng.standard_normal((num_tokens, hidden)).astype(np.float32)
        weight = np.ones((hidden,), dtype=np.float32)

        angles = np.outer(np.arange(32, dtype=np.float32), np.linspace(0.01, 1.0, rotary_dim // 2, dtype=np.float32))
        cos_sin = np.concatenate([np.cos(angles), np.sin(angles)], axis=-1).astype(np.float32)
        positions = np.array([0, 3, 7, 15, 31], dtype=np.int32)

        out = rmsnorm_rope(x, weight, cos_sin, positions, num_heads, head_dim, rotary_dim)
        rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-6)
        normed = (x / rms).reshape(num_tokens, num_heads, head_dim)
        out_heads = out.reshape(num_tokens, num_heads, head_dim)

        # Orthogonal 2D rotation preserves L2 norm on the rotary slice; tail slice is unchanged.
        np.testing.assert_allclose(
            np.linalg.norm(out_heads[:, :, :rotary_dim], axis=-1),
            np.linalg.norm(normed[:, :, :rotary_dim], axis=-1),
            rtol=1e-5,
            atol=1e-5,
        )
        np.testing.assert_allclose(out_heads[:, :, rotary_dim:], normed[:, :, rotary_dim:], rtol=1e-6, atol=1e-6)


class SchedulerAndPDSimTest(unittest.TestCase):
    def test_chunked_prefill_and_prefix_reuse_lifecycle(self) -> None:
        cache = RadixKVCache(num_blocks=64, page_size=8)
        sched = ContinuousBatchScheduler(cache, max_num_batched_tokens=16, max_running_seqs=8, chunked_prefill_size=12)

        shared = list(range(1, 17))  # 16 tokens = 2 full pages
        r1 = SequenceRequest(req_id=1, prompt_tokens=shared + [101, 102, 103, 104], max_new_tokens=3)
        sched.add_request(r1)

        # 20 prompt tokens with chunk=12 -> 2 prefill steps + 2 decode steps = 4 steps total.
        steps = 0
        while sched.waiting or sched.running:
            plan = sched.step(now_ms=steps * 10.0)
            self.assertLessEqual(plan.total_tokens, 16)
            steps += 1
        self.assertEqual(len(r1.generated_tokens), 3)

        # Second request shares 16-token prefix -> should hit 16 cached tokens immediately!
        r2 = SequenceRequest(req_id=2, prompt_tokens=shared + [201, 202, 203, 204], max_new_tokens=2)
        sched.add_request(r2)
        while sched.waiting or sched.running:
            sched.step(now_ms=100.0)
        self.assertEqual(r2.prefix_cached_tokens, 16)
        self.assertEqual(cache.available_blocks, 64)

    def test_pd_disaggregation_reduces_tail_tpot_under_long_prefills(self) -> None:
        sim = DisaggregatedPDSimulator()
        res = sim.compare_workload(num_requests=20, prompt_len=2048, shared_prefix=1536, output_len=24)
        self.assertLess(res["disagg_tpot_p99_ms"], res["colocated_tpot_p99_ms"] * 0.6)


if __name__ == "__main__":
    unittest.main()
