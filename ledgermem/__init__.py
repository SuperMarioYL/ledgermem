"""LedgerMem — retrieval-attribution ledger for agent memory.

LedgerMem proves *which* stored memory rows actually changed an agent's action
on a given turn, by running a leave-one-out replay ablation against an
OpenAI-compatible endpoint at fixed seed / temperature 0. Rows whose removal
leaves the output unchanged are inert (safe to prune); rows whose removal moves
the output are causal.

Public modules:
    store          SQLite ledger (turns / memory rows / influence deltas).
    replay_client  Deterministic OpenAI-compatible chat client.
    metrics        Output-delta metrics + noise-floor confidence band.
    adapters.base  MemoryAdapter interface for normalizing store exports.
"""

__version__ = "0.10.0"

__all__ = ["__version__"]
