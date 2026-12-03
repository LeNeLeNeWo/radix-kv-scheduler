# radix-kv-scheduler

Compact, dependency-light reference implementation of the core KV cache and scheduling primitives used in modern LLM serving engines (`SGLang` / `vLLM`):

- **Page-Aligned Radix Prefix Cache (`csrc/radix_block_pool.hpp`, `radix_kv/radix_cache.py`)**: Reference-counted radix tree indexed at `page_size` granularity with LRU leaf eviction and ancestor pinning (`lock_ref > 0`), modeling why unaligned prefix lengths reuse `floor(L / page_size) * page_size` tokens.
- **Paged KV & Fused RMSNorm-RoPE CUDA Kernels (`csrc/paged_kv_kernels.cu`, `radix_kv/attention_ref.py`)**:
  - `reshape_and_cache_bf16_kernel`: 128-bit vectorized (`uint4`) BF16 scatter into `[num_blocks, 2, page_size, num_kv_heads, head_dim]` pages with negative-slot skipping for padded CUDA Graph batches.
  - `fused_rmsnorm_rope_bf16_kernel`: Single-pass warp-shuffle (`__shfl_xor_sync`) RMSNorm + NeoX rotary embedding to avoid extra HBM round-trips during decode.
  - `paged_gqa_attention`: Causal Grouped-Query Attention reference reading directly from non-contiguous block tables across mixed decode (`q_len = 1`) and chunked prefill (`q_len > 1`) batches.
- **Decode-Prioritized Continuous Batching & P/D Simulator (`radix_kv/scheduler.py`)**: Enforces `chunked_prefill_size` and `max_num_batched_tokens` budgets, supports KV block preemption under memory pressure, and compares colocated vs. Prefill-Decode disaggregated tail `TPOT p99`.

## Layout

```text
radix-kv-scheduler/
├── csrc/
│   ├── radix_block_pool.hpp     # C++17 page-aligned Radix tree & physical block allocator
│   └── paged_kv_kernels.cu      # CUDA BF16 paged KV scatter & fused RMSNorm + RoPE kernels
├── radix_kv/
│   ├── radix_cache.py           # Python Radix KV cache manager with duplicate-page reclamation
│   ├── attention_ref.py         # NumPy reference for paged GQA, slot scatter, and RMSNorm-RoPE
│   └── scheduler.py             # Chunked-prefill continuous batch scheduler & P/D trace simulator
└── tests/
    ├── test_cpp_radix.cpp       # Native C++17 test suite for RadixBlockPool
    └── test_runtime.py          # End-to-end Python + C++17 invariant & numerical tests
```

## Quick Start

Requires Python 3.9+, `numpy`, and a C++17 compiler (`clang++` or `g++`); `nvcc` is only needed when compiling `csrc/paged_kv_kernels.cu` on a CUDA host.

```bash
# Run Python + native C++17 unit tests
python3 -m unittest discover -s tests -v

# Compare colocated chunked-prefill vs. P/D disaggregated tail TPOT
python3 -m radix_kv --requests 24 --prompt-len 2048 --shared-prefix 1536 --output-len 32
```

Optional CUDA object compilation check on Linux/CUDA hosts:

```bash
nvcc -std=c++17 -O3 -arch=sm_90 -c csrc/paged_kv_kernels.cu -o build/paged_kv_kernels.o
```

## License

MIT License
