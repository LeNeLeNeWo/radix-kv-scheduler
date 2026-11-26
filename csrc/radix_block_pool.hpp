#pragma once

#include <algorithm>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace radix_kv {

struct MatchResult {
    std::vector<int32_t> matched_blocks;
    size_t matched_tokens = 0;
};

class RadixBlockPool {
public:
    struct Node {
        Node* parent = nullptr;
        uint64_t key_hash = 0;
        int32_t block_id = -1;
        int32_t lock_ref = 0;
        uint64_t last_access = 0;
        std::vector<int32_t> page_tokens;
        std::unordered_map<uint64_t, std::unique_ptr<Node>> children;
    };

    RadixBlockPool(size_t num_blocks, size_t page_size)
        : num_blocks_(num_blocks), page_size_(page_size), root_(std::make_unique<Node>()) {
        if (num_blocks == 0 || page_size == 0) {
            throw std::invalid_argument("num_blocks and page_size must be positive");
        }
        free_blocks_.reserve(num_blocks);
        for (int32_t i = static_cast<int32_t>(num_blocks) - 1; i >= 0; --i) {
            free_blocks_.push_back(i);
        }
        root_->last_access = ++clock_;
    }

    size_t num_blocks() const noexcept { return num_blocks_; }
    size_t page_size() const noexcept { return page_size_; }
    size_t num_free_blocks() const noexcept { return free_blocks_.size(); }
    size_t num_evictable_blocks() const noexcept { return evictable_blocks_; }

    // Matches page-aligned token prefixes and increments active lock count on the deepest node.
    MatchResult acquire_prefix(const std::vector<int32_t>& tokens, Node** out_handle = nullptr) {
        Node* curr = root_.get();
        curr->last_access = ++clock_;
        MatchResult res;

        const size_t full_pages = tokens.size() / page_size_;
        for (size_t p = 0; p < full_pages; ++p) {
            const uint64_t h = hash_page(tokens.data() + p * page_size_);
            auto it = curr->children.find(h);
            if (it == curr->children.end() || !page_equals(it->second.get(), tokens.data() + p * page_size_)) {
                break;
            }
            curr = it->second.get();
            curr->last_access = ++clock_;
            res.matched_blocks.push_back(curr->block_id);
            res.matched_tokens += page_size_;
        }

        lock_path(curr);
        if (out_handle != nullptr) {
            *out_handle = curr;
        }
        return res;
    }

    // Inserts full pages of a token sequence into the radix tree, allocating or reusing blocks.
    std::vector<int32_t> insert_prefix(const std::vector<int32_t>& tokens, Node** out_handle = nullptr) {
        Node* curr = root_.get();
        curr->last_access = ++clock_;
        std::vector<int32_t> block_table;

        const size_t full_pages = tokens.size() / page_size_;
        block_table.reserve(full_pages);

        for (size_t p = 0; p < full_pages; ++p) {
            const int32_t* page_ptr = tokens.data() + p * page_size_;
            const uint64_t h = hash_page(page_ptr);
            auto it = curr->children.find(h);
            if (it != curr->children.end() && page_equals(it->second.get(), page_ptr)) {
                curr = it->second.get();
                curr->last_access = ++clock_;
                block_table.push_back(curr->block_id);
                continue;
            }

            const int32_t blk = allocate_block_with_protected_ancestors(curr);
            auto child = std::make_unique<Node>();
            child->parent = curr;
            child->key_hash = h;
            child->block_id = blk;
            child->page_tokens.assign(page_ptr, page_ptr + page_size_);
            child->last_access = ++clock_;

            Node* child_raw = child.get();
            curr->children.emplace(h, std::move(child));
            ++evictable_blocks_;
            curr = child_raw;
            block_table.push_back(blk);
        }

        lock_path(curr);
        if (out_handle != nullptr) {
            *out_handle = curr;
        }
        return block_table;
    }

    int32_t allocate_unshared_block() {
        return allocate_block_with_protected_ancestors(root_.get());
    }

    void free_unshared_block(int32_t block_id) {
        free_blocks_.push_back(block_id);
    }

    void release_handle(Node* handle) {
        Node* curr = handle;
        while (curr != nullptr && curr != root_.get()) {
            if (curr->lock_ref <= 0) {
                throw std::logic_error("release_handle called on unlocked radix node");
            }
            --curr->lock_ref;
            if (curr->lock_ref == 0) {
                ++evictable_blocks_;
            }
            curr = curr->parent;
        }
    }

private:
    uint64_t hash_page(const int32_t* ptr) const noexcept {
        uint64_t h = 14695981039346656037ULL;
        for (size_t i = 0; i < page_size_; ++i) {
            h ^= static_cast<uint64_t>(static_cast<uint32_t>(ptr[i]));
            h *= 1099511628211ULL;
        }
        return h;
    }

    bool page_equals(const Node* node, const int32_t* ptr) const noexcept {
        return node->page_tokens.size() == page_size_ &&
               std::equal(node->page_tokens.begin(), node->page_tokens.end(), ptr);
    }

    void lock_path(Node* node) {
        Node* curr = node;
        while (curr != nullptr && curr != root_.get()) {
            if (curr->lock_ref == 0) {
                --evictable_blocks_;
            }
            ++curr->lock_ref;
            curr = curr->parent;
        }
    }

    int32_t allocate_block_with_protected_ancestors(Node* protected_leaf) {
        if (free_blocks_.empty()) {
            evict_one_lru_leaf(protected_leaf);
        }
        if (free_blocks_.empty()) {
            throw std::runtime_error("out of KV cache blocks");
        }
        const int32_t blk = free_blocks_.back();
        free_blocks_.pop_back();
        return blk;
    }

    bool is_ancestor(const Node* candidate, const Node* leaf) const noexcept {
        const Node* curr = leaf;
        while (curr != nullptr) {
            if (curr == candidate) {
                return true;
            }
            curr = curr->parent;
        }
        return false;
    }

    void collect_evictable_leaves(Node* node, const Node* protected_leaf, std::vector<Node*>& out) {
        if (node != root_.get() && node->children.empty() && node->lock_ref == 0 &&
            !is_ancestor(node, protected_leaf)) {
            out.push_back(node);
            return;
        }
        for (auto& kv : node->children) {
            collect_evictable_leaves(kv.second.get(), protected_leaf, out);
        }
    }

    void evict_one_lru_leaf(const Node* protected_leaf) {
        std::vector<Node*> leaves;
        collect_evictable_leaves(root_.get(), protected_leaf, leaves);
        if (leaves.empty()) {
            return;
        }
        auto victim_it = std::min_element(
            leaves.begin(), leaves.end(),
            [](const Node* a, const Node* b) { return a->last_access < b->last_access; });
        Node* victim = *victim_it;
        free_blocks_.push_back(victim->block_id);
        --evictable_blocks_;
        victim->parent->children.erase(victim->key_hash);
    }

    size_t num_blocks_;
    size_t page_size_;
    uint64_t clock_ = 0;
    size_t evictable_blocks_ = 0;
    std::vector<int32_t> free_blocks_;
    std::unique_ptr<Node> root_;
};

}  // namespace radix_kv
