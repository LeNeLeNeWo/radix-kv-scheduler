from __future__ import annotations

import argparse
import math
from collections import deque
from dataclasses import dataclass, field

from .radix_cache import RadixKVCache, _RadixNode


@dataclass
class SequenceRequest:
    req_id: int
    prompt_tokens: list[int]
    max_new_tokens: int
    arrival_ms: float = 0.0
    block_table: list[int] = field(default_factory=list)
    computed_tokens: int = 0
    generated_tokens: list[int] = field(default_factory=list)
    prefix_cached_tokens: int = 0
    radix_handle: _RadixNode | None = None
    first_token_ms: float | None = None
    finish_ms: float | None = None

    @property
    def total_tokens(self) -> int:
        return len(self.prompt_tokens) + len(self.generated_tokens)

    @property
    def is_prefill_complete(self) -> bool:
        return self.computed_tokens >= len(self.prompt_tokens)

    @property
    def is_finished(self) -> bool:
        return len(self.generated_tokens) >= self.max_new_tokens


@dataclass(frozen=True)
class ScheduledItem:
    req: SequenceRequest
    token_budget: int
    slot_mapping: list[int]
    is_decode: bool


@dataclass(frozen=True)
class BatchPlan:
    items: list[ScheduledItem]
    decode_tokens: int
    prefill_tokens: int

    @property
    def total_tokens(self) -> int:
        return self.decode_tokens + self.prefill_tokens


class ContinuousBatchScheduler:
    """Decode-prioritized continuous batching scheduler with chunked prefill budget."""

    def __init__(
        self,
        kv_cache: RadixKVCache,
        max_num_batched_tokens: int = 2048,
        max_running_seqs: int = 64,
        chunked_prefill_size: int = 512,
    ) -> None:
        self.kv_cache = kv_cache
        self.max_num_batched_tokens = max_num_batched_tokens
        self.max_running_seqs = max_running_seqs
        self.chunked_prefill_size = chunked_prefill_size
        self.waiting: deque[SequenceRequest] = deque()
        self.running: list[SequenceRequest] = []
        self.finished: list[SequenceRequest] = []

    def add_request(self, req: SequenceRequest) -> None:
        self.waiting.append(req)

    def _ensure_capacity_for_tokens(self, req: SequenceRequest, target_tokens: int) -> bool:
        page_size = self.kv_cache.page_size
        needed_blocks = math.ceil(target_tokens / page_size)
        delta = needed_blocks - len(req.block_table)
        if delta <= 0:
            return True
        if self.kv_cache.available_blocks < delta:
            return False
        new_blocks = self.kv_cache.allocate_blocks(delta, protected_node=req.radix_handle)
        req.block_table.extend(new_blocks)
        return True

    def _slots_for_range(self, req: SequenceRequest, start_tok: int, count: int) -> list[int]:
        ps = self.kv_cache.page_size
        return [req.block_table[pos // ps] * ps + (pos % ps) for pos in range(start_tok, start_tok + count)]

    def step(self, now_ms: float = 0.0, next_token_base: int = 10000) -> BatchPlan:
        items: list[ScheduledItem] = []
        budget_left = self.max_num_batched_tokens
        decode_tokens = 0
        prefill_tokens = 0

        # 1. Schedule active decode sequences first to protect TPOT.
        still_running: list[SequenceRequest] = []
        for req in self.running:
            if req.is_prefill_complete:
                if budget_left < 1:
                    still_running.append(req)
                    continue
                if not self._ensure_capacity_for_tokens(req, req.computed_tokens + 1):
                    # Preempt latest sequence back to waiting queue under KV pressure.
                    self._preempt(req)
                    continue
                slots = self._slots_for_range(req, req.computed_tokens, 1)
                items.append(ScheduledItem(req=req, token_budget=1, slot_mapping=slots, is_decode=True))
                budget_left -= 1
                decode_tokens += 1
            still_running.append(req)
        self.running = still_running

        # 2. Schedule in-flight chunked prefills.
        for req in list(self.running):
            if req.is_prefill_complete or budget_left <= 0:
                continue
            rem = len(req.prompt_tokens) - req.computed_tokens
            chunk = min(rem, self.chunked_prefill_size, budget_left)
            if not self._ensure_capacity_for_tokens(req, req.computed_tokens + chunk):
                continue
            slots = self._slots_for_range(req, req.computed_tokens, chunk)
            items.append(ScheduledItem(req=req, token_budget=chunk, slot_mapping=slots, is_decode=False))
            budget_left -= chunk
            prefill_tokens += chunk

        # 3. Admit waiting requests with Radix prefix lookup.
        while self.waiting and budget_left > 0 and len(self.running) < self.max_running_seqs:
            req = self.waiting[0]
            match = self.kv_cache.match_prefix(req.prompt_tokens)
            # Keep at least 1 token to compute logits for the first output token.
            effective_cached = min(match.matched_tokens, max(0, len(req.prompt_tokens) - 1))
            kept_pages = effective_cached // self.kv_cache.page_size
            effective_cached = kept_pages * self.kv_cache.page_size

            rem = len(req.prompt_tokens) - effective_cached
            chunk = min(rem, self.chunked_prefill_size, budget_left)
            needed_total_blocks = math.ceil((effective_cached + chunk) / self.kv_cache.page_size)
            new_blocks_needed = needed_total_blocks - kept_pages

            if self.kv_cache.available_blocks < new_blocks_needed:
                self.kv_cache.release(match.handle)
                break

            self.waiting.popleft()
            req.radix_handle = match.handle
            req.block_table = list(match.block_ids[:kept_pages])
            req.computed_tokens = effective_cached
            req.prefix_cached_tokens = effective_cached
            if new_blocks_needed > 0:
                req.block_table.extend(
                    self.kv_cache.allocate_blocks(new_blocks_needed, protected_node=req.radix_handle)
                )

            slots = self._slots_for_range(req, req.computed_tokens, chunk)
            self.running.append(req)
            items.append(ScheduledItem(req=req, token_budget=chunk, slot_mapping=slots, is_decode=False))
            budget_left -= chunk
            prefill_tokens += chunk

        # 4. Commit token progress and retire completed sequences.
        for idx, item in enumerate(items):
            req = item.req
            req.computed_tokens += item.token_budget
            if item.is_decode or req.is_prefill_complete:
                req.generated_tokens.append(next_token_base + req.req_id + len(req.generated_tokens) + idx)
                if req.first_token_ms is None:
                    req.first_token_ms = now_ms
            if req.is_finished:
                req.finish_ms = now_ms
                self._retire(req)

        return BatchPlan(items=items, decode_tokens=decode_tokens, prefill_tokens=prefill_tokens)

    def _preempt(self, req: SequenceRequest) -> None:
        ps = self.kv_cache.page_size
        shared_pages = req.prefix_cached_tokens // ps
        unshared = req.block_table[shared_pages:]
        if unshared:
            self.kv_cache.free_unshared_blocks(unshared)
        if req.radix_handle is not None:
            self.kv_cache.release(req.radix_handle)
            req.radix_handle = None
        req.block_table.clear()
        req.computed_tokens = 0
        req.prefix_cached_tokens = 0
        self.waiting.appendleft(req)

    def _retire(self, req: SequenceRequest) -> None:
        self.running.remove(req)
        full_seq = req.prompt_tokens + req.generated_tokens[:-1]
        full_pages = len(full_seq) // self.kv_cache.page_size
        cached_blocks = req.block_table[:full_pages]
        tail_blocks = req.block_table[full_pages:]

        handle, redundant = self.kv_cache.cache_finished_prefix(
            full_seq, cached_blocks, prev_handle=req.radix_handle
        )
        self.kv_cache.release(handle)
        req.radix_handle = None
        if redundant:
            self.kv_cache.free_unshared_blocks(redundant)
        if tail_blocks:
            self.kv_cache.free_unshared_blocks(tail_blocks)
        self.finished.append(req)


class DisaggregatedPDSimulator:
    """Analytical trace simulator comparing colocated vs P/D disaggregated tail TPOT.

    Models a Roofline step cost `t_step = max(t_mem_base, tokens * flop_ms_per_tok)`
    so colocated chunked prefills stretch concurrent decode steps, whereas P/D
    disaggregation isolates decode workers behind an asynchronous KV transfer link.
    """

    def __init__(
        self,
        decode_base_ms: float = 8.8,
        compute_ms_per_token: float = 0.032,
        kv_bytes_per_token: int = 57344,
        rdma_bw_gbps: float = 12.5,
    ) -> None:
        self.decode_base_ms = decode_base_ms
        self.compute_ms_per_token = compute_ms_per_token
        self.kv_bytes_per_token = kv_bytes_per_token
        self.rdma_bw_gbps = rdma_bw_gbps

    def step_latency_ms(self, total_batched_tokens: int) -> float:
        return max(self.decode_base_ms, total_batched_tokens * self.compute_ms_per_token)

    def kv_transfer_ms(self, prompt_tokens: int) -> float:
        total_bytes = prompt_tokens * self.kv_bytes_per_token
        return (total_bytes / (self.rdma_bw_gbps * 1e9)) * 1e3 + 0.35

    def compare_workload(
        self, num_requests: int = 24, prompt_len: int = 2048, shared_prefix: int = 1536, output_len: int = 32
    ) -> dict[str, float]:
        def _make_requests() -> list[SequenceRequest]:
            prefix = list(range(100, 100 + shared_prefix))
            reqs = []
            for i in range(num_requests):
                suffix = [100000 + i * 2048 + j for j in range(prompt_len - shared_prefix)]
                reqs.append(
                    SequenceRequest(
                        req_id=i,
                        prompt_tokens=prefix + suffix,
                        max_new_tokens=output_len,
                        arrival_ms=i * 18.0,
                    )
                )
            return reqs

        # 1. Colocated continuous batching with chunked prefill.
        coloc_cache = RadixKVCache(num_blocks=4096, page_size=16)
        coloc_sched = ContinuousBatchScheduler(
            coloc_cache, max_num_batched_tokens=1024, max_running_seqs=32, chunked_prefill_size=512
        )
        pending = deque(_make_requests())
        now_ms = 0.0
        coloc_step_tpots: list[float] = []
        while pending or coloc_sched.waiting or coloc_sched.running:
            while pending and pending[0].arrival_ms <= now_ms:
                coloc_sched.add_request(pending.popleft())
            if not coloc_sched.waiting and not coloc_sched.running and pending:
                now_ms = pending[0].arrival_ms
                continue
            plan = coloc_sched.step(now_ms=now_ms)
            dt = self.step_latency_ms(plan.total_tokens)
            if plan.decode_tokens > 0:
                coloc_step_tpots.extend([dt] * plan.decode_tokens)
            now_ms += dt

        # 2. Disaggregated P/D: prefill pool runs prefill + KV RDMA transfer; decode pool runs pure decode.
        prefill_cache = RadixKVCache(num_blocks=4096, page_size=16)
        disagg_reqs = _make_requests()
        p_cursor_ms = 0.0
        ready_for_decode: list[tuple[float, SequenceRequest]] = []
        for req in disagg_reqs:
            match = prefill_cache.match_prefix(req.prompt_tokens)
            uncached = max(1, len(req.prompt_tokens) - match.matched_tokens)
            needed = math.ceil(len(req.prompt_tokens) / prefill_cache.page_size) - len(match.block_ids)
            blks = list(match.block_ids) + prefill_cache.allocate_blocks(max(0, needed), match.handle)
            handle, redundant = prefill_cache.cache_finished_prefix(req.prompt_tokens, blks, match.handle)
            prefill_cache.release(handle)
            if redundant:
                prefill_cache.free_unshared_blocks(redundant)

            start_ms = max(req.arrival_ms, p_cursor_ms)
            p_ms = self.step_latency_ms(uncached)
            xfer_ms = self.kv_transfer_ms(len(req.prompt_tokens))
            p_cursor_ms = start_ms + p_ms
            req.first_token_ms = p_cursor_ms + xfer_ms
            ready_for_decode.append((req.first_token_ms, req))

        disagg_step_tpots = [self.step_latency_ms(min(len(disagg_reqs), 16))] * (
            num_requests * (output_len - 1)
        )

        coloc_sorted = sorted(coloc_step_tpots)
        disagg_sorted = sorted(disagg_step_tpots)
        coloc_ttfts = sorted((r.first_token_ms or 0.0) - r.arrival_ms for r in coloc_sched.finished)
        disagg_ttfts = sorted((r.first_token_ms or 0.0) - r.arrival_ms for r in disagg_reqs)

        def _pct(vals: list[float], q: float) -> float:
            idx = min(len(vals) - 1, max(0, int(math.ceil(q * len(vals))) - 1))
            return vals[idx]

        return {
            "colocated_ttft_p95_ms": _pct(coloc_ttfts, 0.95),
            "disagg_ttft_p95_ms": _pct(disagg_ttfts, 0.95),
            "colocated_tpot_p99_ms": _pct(coloc_sorted, 0.99),
            "disagg_tpot_p99_ms": _pct(disagg_sorted, 0.99),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulate Radix KV + Chunked Prefill vs P/D Disaggregation.")
    parser.add_argument("--requests", type=int, default=24)
    parser.add_argument("--prompt-len", type=int, default=2048)
    parser.add_argument("--shared-prefix", type=int, default=1536)
    parser.add_argument("--output-len", type=int, default=32)
    args = parser.parse_args()

    sim = DisaggregatedPDSimulator()
    metrics = sim.compare_workload(
        num_requests=args.requests,
        prompt_len=args.prompt_len,
        shared_prefix=args.shared_prefix,
        output_len=args.output_len,
    )
    print(
        f"Workload: {args.requests} reqs, ISL={args.prompt_len} (shared={args.shared_prefix}), "
        f"OSL={args.output_len}"
    )
    print(f"  Colocated (chunk=512) : TTFT p95 = {metrics['colocated_ttft_p95_ms']:6.2f} ms | "
          f"TPOT p99 = {metrics['colocated_tpot_p99_ms']:5.2f} ms")
    print(f"  P/D Disaggregated     : TTFT p95 = {metrics['disagg_ttft_p95_ms']:6.2f} ms | "
          f"TPOT p99 = {metrics['disagg_tpot_p99_ms']:5.2f} ms")


if __name__ == "__main__":
    main()
