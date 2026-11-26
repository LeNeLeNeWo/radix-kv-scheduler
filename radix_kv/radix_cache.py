from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class _RadixNode:
    parent: _RadixNode | None = None
    page_key: tuple[int, ...] = ()
    block_id: int = -1
    lock_ref: int = 0
    last_access: int = 0
    children: dict[tuple[int, ...], _RadixNode] = field(default_factory=dict)


@dataclass(frozen=True)
class MatchResult:
    block_ids: list[int]
    matched_tokens: int
    handle: _RadixNode


class RadixKVCache:
    """Page-aligned Radix prefix cache and physical KV block allocator.

    Tokens are indexed at `page_size` granularity. Any trailing `(L % page_size)`
    tokens remain unshared until a full page boundary is crossed, matching the
    page-table invariant required by paged attention kernels.
    """

    def __init__(self, num_blocks: int, page_size: int = 16) -> None:
        if num_blocks <= 0 or page_size <= 0:
            raise ValueError("num_blocks and page_size must be positive")
        self.num_blocks = num_blocks
        self.page_size = page_size
        self._clock = 0
        self._free_blocks = list(range(num_blocks - 1, -1, -1))
        self._root = _RadixNode(last_access=self._tick())
        self._evictable_blocks = 0

    def _tick(self) -> int:
        self._clock += 1
        return self._clock

    @property
    def num_free_blocks(self) -> int:
        return len(self._free_blocks)

    @property
    def num_evictable_blocks(self) -> int:
        return self._evictable_blocks

    @property
    def available_blocks(self) -> int:
        return len(self._free_blocks) + self._evictable_blocks

    def match_prefix(self, tokens: list[int] | tuple[int, ...]) -> MatchResult:
        curr = self._root
        curr.last_access = self._tick()
        blocks: list[int] = []
        full_pages = len(tokens) // self.page_size

        for p in range(full_pages):
            key = tuple(tokens[p * self.page_size : (p + 1) * self.page_size])
            child = curr.children.get(key)
            if child is None:
                break
            curr = child
            curr.last_access = self._tick()
            blocks.append(curr.block_id)

        self._lock_path(curr)
        return MatchResult(block_ids=blocks, matched_tokens=len(blocks) * self.page_size, handle=curr)

    def cache_finished_prefix(
        self,
        tokens: list[int] | tuple[int, ...],
        block_ids: list[int],
        prev_handle: _RadixNode | None = None,
    ) -> tuple[_RadixNode, list[int]]:
        """Registers newly populated full pages into the radix tree.

        If another concurrent request already inserted an identical page, the
        duplicate physical block is returned to the caller for immediate release.
        """
        if prev_handle is not None:
            self.release(prev_handle)

        curr = self._root
        curr.last_access = self._tick()
        full_pages = min(len(tokens) // self.page_size, len(block_ids))
        redundant_blocks: list[int] = []

        for p in range(full_pages):
            key = tuple(tokens[p * self.page_size : (p + 1) * self.page_size])
            existing = curr.children.get(key)
            if existing is not None:
                existing.last_access = self._tick()
                if existing.block_id != block_ids[p]:
                    redundant_blocks.append(block_ids[p])
                    block_ids[p] = existing.block_id
                curr = existing
            else:
                node = _RadixNode(
                    parent=curr,
                    page_key=key,
                    block_id=block_ids[p],
                    last_access=self._tick(),
                )
                curr.children[key] = node
                self._evictable_blocks += 1
                curr = node

        self._lock_path(curr)
        return curr, redundant_blocks

    def allocate_blocks(self, count: int, protected_node: _RadixNode | None = None) -> list[int]:
        if count < 0:
            raise ValueError("count must be non-negative")
        allocated: list[int] = []
        for _ in range(count):
            if not self._free_blocks:
                self._evict_one_lru_leaf(protected_node)
            if not self._free_blocks:
                self._free_blocks.extend(reversed(allocated))
                raise MemoryError(f"KV block pool exhausted (requested {count} blocks)")
            allocated.append(self._free_blocks.pop())
        return allocated

    def free_unshared_blocks(self, block_ids: list[int]) -> None:
        for blk in block_ids:
            self._free_blocks.append(blk)

    def release(self, handle: _RadixNode) -> None:
        curr: _RadixNode | None = handle
        while curr is not None and curr is not self._root:
            if curr.lock_ref <= 0:
                raise RuntimeError("attempted to release unlocked radix node")
            curr.lock_ref -= 1
            if curr.lock_ref == 0:
                self._evictable_blocks += 1
            curr = curr.parent

    def _lock_path(self, node: _RadixNode) -> None:
        curr: _RadixNode | None = node
        while curr is not None and curr is not self._root:
            if curr.lock_ref == 0:
                self._evictable_blocks -= 1
            curr.lock_ref += 1
            curr = curr.parent

    @staticmethod
    def _is_ancestor(candidate: _RadixNode, leaf: _RadixNode | None) -> bool:
        curr = leaf
        while curr is not None:
            if curr is candidate:
                return True
            curr = curr.parent
        return False

    def _collect_evictable_leaves(
        self, node: _RadixNode, protected_node: _RadixNode | None, out: list[_RadixNode]
    ) -> None:
        if (
            node is not self._root
            and not node.children
            and node.lock_ref == 0
            and not self._is_ancestor(node, protected_node)
        ):
            out.append(node)
            return
        for child in node.children.values():
            self._collect_evictable_leaves(child, protected_node, out)

    def _evict_one_lru_leaf(self, protected_node: _RadixNode | None) -> None:
        leaves: list[_RadixNode] = []
        self._collect_evictable_leaves(self._root, protected_node, leaves)
        if not leaves:
            return
        victim = min(leaves, key=lambda n: n.last_access)
        assert victim.parent is not None
        del victim.parent.children[victim.page_key]
        self._evictable_blocks -= 1
        self._free_blocks.append(victim.block_id)
