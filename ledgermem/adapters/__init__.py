"""Memory-store adapters.

An adapter normalizes a store's native export into LedgerMem's own per-row
format (a ``MemoryRow``-dict): ``{source, role, content, external_id?,
raw_json?}``. The :class:`~ledgermem.adapters.base.MemoryAdapter` protocol is
the single extension seam.

Concrete adapters land in Stage B:
    claude_mem  -> parses a claude-mem ``export.json`` (observations[] +
                   summaries[] + prompts[]).
    mem0        -> parses a mem0 ``get_all()`` ``{"results": [...]}`` dump.
"""

from ledgermem.adapters.base import MemoryAdapter, MemoryRowDict

__all__ = ["MemoryAdapter", "MemoryRowDict"]
