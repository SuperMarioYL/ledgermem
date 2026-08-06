# Changelog

All notable changes to this project are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Planned
- Native claude-mem / mem0 adapters (no hand-transform step).
- Hosted team tier: shared-store dead-row cost dashboard + a CI "proof-of-use" gate.

## [0.3.0] - 2026-08-07

Two correctness fixes plus one feature: stop the uncaught `turn_key` UNIQUE
crash on capture→replay (or replay×2); stop `_load` from masking a real
missing sub-dependency as "ships in a later milestone"; make the advertised
`token_logprob` delta_kind real via `logprobs=True` on the replay client.

### Fixed
- **turn_key UNIQUE crash on capture→replay (`fix-replay-turn-key-unique-crash`).**
  `store.py` declared `turn.turn_key TEXT UNIQUE` but `insert_turn` did a plain
  `INSERT` with no `ON CONFLICT`, so the documented `capture`→`replay` flow
  (and re-running `replay` to iterate) against the SAME keyed ledger raised
  `sqlite3.IntegrityError: UNIQUE constraint failed: turn.turn_key` and aborted
  with a raw traceback. `insert_turn` now uses `INSERT OR REPLACE` so re-running
  replay on a keyed trace is idempotent (the old turn cascade-drops its rows +
  influence, then a fresh turn is inserted); the UNIQUE constraint is kept.
- **`_load` ImportError mislabel (`fix-cli-load-importerror-mislabel`).**
  `_load` caught a bare `ImportError` and always emitted "the {module} module
  ships in a later milestone", masking a real missing sub-dependency (e.g.
  `httpx` in a partial install): `import ledgermem.ablation` failed inside
  `import httpx`, and `ledgermem replay` falsely reported the ablation module as
  unreleased. `_load` now inspects the `ModuleNotFoundError`'s `name` and, when
  the failure originates in a third-party sub-import, surfaces that dependency by
  name (e.g. "`ledgermem replay` needs the `httpx` package…"); only when
  `ledgermem.<module>` itself is absent does it fall back to the milestone
  message.

### Added
- **`token_logprob` is a real delta_kind (`complete-token-logprob-delta-kind`).**
  `metrics.token_logprob_distance` was a placeholder that raised "requires
  logprobs in the replay response". The replay client now carries parsed
  `choices[0].logprobs.content` on `ChatResult.logprobs`, and `ablate_turn`
  requests `logprobs=True` (+ `top_logprobs`) on every completion when
  `--kind token_logprob` is selected — so the per-token logprob delta is
  computed (mean per-token logprob drop, squashed to `0..1`), not raised. It is
  opt-in behind the existing `--kind` flag, so the default behavior is
  unchanged; the persisted `ablated_output` stays the assistant text. Calling
  `token_logprob_distance` with plain strings still raises the clear message.

## [0.2.0] - 2026-08-02

Iteration on the shipped primitive — two correctness fixes plus a CLI reachability fix.

### Fixed
- **delta_kind vocabulary alignment (`fix-delta-kind-vocabulary`).** The store
  advertised `token_logprob` / `tool_call_diff` that `metrics.compute_delta`
  rejected as "unknown metric", and rejected the implemented `token_set_jaccard`.
  `token_set_jaccard` is now a valid `delta_kind`; `tool_call_diff` is implemented
  (edit distance over the tool-call name sequence the replay client renders into
  `ChatResult.text`); `token_logprob` now raises a clear "requires logprobs in the
  replay response" message instead of crashing as unknown.
- **replay config fidelity (`fix-replay-config-fidelity`).** `ledgermem replay`
  persisted the trace's baked-in `seed`/`temperature` even when the replay client
  used the CLI values, so the ledger could record a seed the replay never used. The
  persisted `endpoint_config` now reflects the resolved config the client actually
  used (with a CLI-value fallback for stub clients).

### Added
- **`--kind` and `--ablation-samples` on `ledgermem replay`
  (`feat-replay-cli-kind-and-samples`).** The metric selection and the multi-sample
  thresholding (the m1 kill criterion) were already implemented in the engine but
  unreachable from the CLI; both are now first-class options.
- `ChatResult.tool_calls` is parsed from `message.tool_calls`, and a tool-call-only
  reply renders its names into `text` so the delta metrics still run.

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

[Unreleased]: https://github.com/SuperMarioYL/ledgermem/compare/v0.3.0...HEAD
[0.3.0]: https://github.com/SuperMarioYL/ledgermem/releases/tag/v0.3.0
[0.2.0]: https://github.com/SuperMarioYL/ledgermem/releases/tag/v0.2.0
[0.1.0]: https://github.com/SuperMarioYL/ledgermem/releases/tag/v0.1.0
