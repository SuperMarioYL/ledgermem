# Changelog

All notable changes to this project are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Planned
- Native claude-mem / mem0 adapters (no hand-transform step).
- Hosted team tier: shared-store dead-row cost dashboard + a CI "proof-of-use" gate.
- Additional delta kinds: `token_logprob` and `tool_call_diff`.

## [0.1.0] - 2026-07-02

First public release — the retrieval-attribution primitive, end to end.

### Added
- **m1 — replay-determinism falsifier.** Output-delta metrics
  (`normalized_edit_distance`, `token_set_jaccard_distance`) and a noise-floor
  thresholder (`ledgermem/metrics.py`): the baseline-variance floor plus a
  `changed` / `unchanged` / `degenerate` verdict with a confidence band, so a
  leave-one-out delta is separable from decoding noise.
- **m2 — ablation ledger.** `ledgermem replay` runs a baseline plus a full
  leave-one-out ablation across the retrieved rows against any OpenAI-compatible
  endpoint at fixed seed / temperature 0, persists Turn / MemoryRow / Influence
  to a SQLite ledger (`ledgermem/store.py`), and prints the shock number.
- **m3 — ledger TUI.** `ledgermem ledger` opens a Textual per-turn
  memory-influence ledger (`ledgermem/tui.py`): rows sorted by influence delta,
  inert rows dimmed as prune candidates, with a headless plain-text fallback.
  `ledgermem prune --dry-run` lists the inert row ids to drop from the store.
- `MemoryAdapter` protocol + a generic JSONL adapter; helpers to hand-transform
  a claude-mem `export.json` or a mem0 `get_all()` dump.
- CLI (`ledgermem capture | replay | ledger | prune`) built on Click.
- Offline demo: `docs/demo.tape` (vhs) driven by a stdlib mock endpoint
  (`docs/mock_endpoint.py`); CI (`ci` / `release` / `demo` workflows).

[Unreleased]: https://github.com/SuperMarioYL/ledgermem/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/SuperMarioYL/ledgermem/releases/tag/v0.1.0
