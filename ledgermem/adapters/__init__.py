"""Memory-store adapters.

An adapter normalizes a store's native export into LedgerMem's own per-row
format (a ``MemoryRow``-dict): ``{source, role, content, external_id?,
raw_json?}``. The :class:`~ledgermem.adapters.base.MemoryAdapter` protocol is
the single extension seam.

Concrete adapters:
    claude_mem  -> the native claude-mem adapter (shipped v0.4.0); parses a
                   claude-mem ``export.json`` (observations[] + summaries[] +
                   prompts[]). Canonical home: ``ledgermem.adapters.claude_mem``.
    mem0        -> parses a mem0 ``get_all()`` ``{"results": [...]}`` dump
                   (``ledgermem.adapters.jsonl.Mem0Adapter``).
"""

from ledgermem.adapters.base import MemoryAdapter, MemoryRowDict

__all__ = ["MemoryAdapter", "MemoryRowDict"]
