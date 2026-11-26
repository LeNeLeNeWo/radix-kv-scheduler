#include "../csrc/radix_block_pool.hpp"

#include <cassert>
#include <iostream>
#include <vector>

int main() {
    using radix_kv::RadixBlockPool;

    // 6 physical pages, page_size = 4 tokens.
    RadixBlockPool pool(6, 4);
    assert(pool.num_free_blocks() == 6);

    // Insert 10 tokens -> 2 full pages (8 tokens), trailing 2 tokens stay unaligned.
    std::vector<int32_t> prompt_a = {10, 11, 12, 13, 20, 21, 22, 23, 99, 100};
    RadixBlockPool::Node* handle_a = nullptr;
    auto blocks_a = pool.insert_prefix(prompt_a, &handle_a);
    assert(blocks_a.size() == 2);
    assert(pool.num_free_blocks() == 4);
    assert(pool.num_evictable_blocks() == 0);  // Locked by handle_a.

    // Query sharing first 4 tokens + 3 tokens (unaligned second page -> only 1 page matched).
    std::vector<int32_t> prompt_b = {10, 11, 12, 13, 20, 21, 22};
    RadixBlockPool::Node* handle_b = nullptr;
    auto match_b = pool.acquire_prefix(prompt_b, &handle_b);
    assert(match_b.matched_tokens == 4);
    assert(match_b.matched_blocks.size() == 1);
    assert(match_b.matched_blocks[0] == blocks_a[0]);

    pool.release_handle(handle_a);
    // Page 0 is still locked by handle_b; page 1 becomes evictable!
    assert(pool.num_evictable_blocks() == 1);

    // Insert a distinct 20-token sequence (5 pages): uses 4 free blocks + evicts unlocked page 1 of prompt_a.
    std::vector<int32_t> prompt_c(20);
    for (int32_t i = 0; i < 20; ++i) {
        prompt_c[i] = 500 + i;
    }
    RadixBlockPool::Node* handle_c = nullptr;
    auto blocks_c = pool.insert_prefix(prompt_c, &handle_c);
    assert(blocks_c.size() == 5);
    assert(pool.num_free_blocks() == 0);

    // Verify locked page 0 of prompt_a/b was NOT evicted.
    RadixBlockPool::Node* handle_check = nullptr;
    auto match_after = pool.acquire_prefix({10, 11, 12, 13, 20, 21, 22, 23}, &handle_check);
    assert(match_after.matched_tokens == 4);

    pool.release_handle(handle_check);
    pool.release_handle(handle_b);
    pool.release_handle(handle_c);
    assert(pool.num_evictable_blocks() == 6);

    std::cout << "C++17 RadixBlockPool tests passed.\n";
    return 0;
}
