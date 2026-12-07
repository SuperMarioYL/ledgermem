# Changelog

All notable changes to this project are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Planned
- Native adapters for further stores (claude-mem is native as of v0.4.0).
- Hosted team tier: shared-store dead-row cost dashboard + a CI "proof-of-use" gate.

## [0.11.0] - 2026-12-08

Three correctness fixes and one documentation fix on the input and verdict
lanes, all found by a post-ship source audit of the v0.10.0 tag (no open issues,
no feature requests; a fix-led minor). The theme: "inert" is a claim the
measurement has to earn — a row is only provably dead when the comparison could
actually discriminate.

### Fixed
- **a malformed native export crashed with a raw `AttributeError`
  (`fix-native-adapter-malformed-export-traceback`).** The adapters assumed
  their export's shape: `ClaudeMemAdapter.rows_from_export` called `data.get`
  on whatever `json.loads` produced, its section mappers called `.get`/`.strip`
  on every element, and `Mem0Adapter.rows_from_get_all` did the same for
  `results[]`. A JSON array export (`[]`), a non-list section
  (`{"observations": "oops"}`), a `null` element (`{"results": [null]}`), or a
  non-string text field therefore raised `AttributeError` — outside
  `capture.load_trace`'s caught tuple — so `ledgermem capture <export>
  --source claude-mem|mem0` printed a traceback instead of the documented
  one-line error. The adapters now validate at their own boundary
  (`export_section` / `text_field` in `adapters/base.py`) and raise a
  message-bearing `ValueError` that becomes the usual `ClickException`; a
  non-string text field maps to `str` content instead of being dropped.
- **an unmeasurable baseline manufactured an all-inert ledger
  (`fix-unmeasurable-baseline-all-inert`).** `noise_floor` returns
  `mean + sigma*spread` with no upper bound while every delta metric is
  normalized to 0..1, so a jittery baseline (reachable at the default
  `--baseline-samples 3` against a temperature>0 endpoint) yields a floor >= 1.0
  that no ablated delta can clear: every row read `unchanged` and `replay`
  printed "N of N retrieved rows never mattered". Separately, the degenerate
  branch required a *non*-degenerate baseline, so a blank baseline reply (a
  reasoning-only endpoint, `content: ""` with no tool calls) made an identical
  blank ablated reply score 0.0 — again inert. `classify_delta` now returns
  `degenerate` (unresolved) for both: a degenerate baseline, or a floor at the
  metric's 1.0 maximum. Inert rows stay provably inert; the unmeasurable turn is
  reported as unresolved instead of an all-clear.
- **`replay` printed a vacuous "0 of 0 retrieved rows never mattered"
  (`fix-zero-row-replay-vacuous-shock`).** `shock_line` always rendered the
  "N of M ... never mattered" headline, so a turn with no retrieved rows (a
  captured turn without rows, or a claude-mem export whose only records were the
  skipped `sessions[]` metadata) displayed a bold all-clear for a turn that was
  never measured, at exit 0, while `prune` reported that same turn honestly.
  `shock_line` now says nothing was ablated and that a rowless turn cannot prove
  any row inert.

### Quality
- **stale `token_logprob` module docs (`quality-stale-token-logprob-docs`).**
  `store.py` still described `token_logprob` as a "known-but-unimplemented kind"
  that "raises a clear message", and `replay_client.ChatResult` called
  `tool_calls` future use. Both shipped in v0.7.0: the kind is registered, the
  ablation requests logprobs and reads `ChatResult.logprobs`. Docs now describe
  the shipped behaviour; no behaviour change.

## [0.10.0] - 2026-11-02

Four correctness fixes and one test-coverage fix on the CLI reporting and
trace-load lanes, all found by a post-ship source audit of the v0.9.0 tag (no
open issues, no feature requests; a fix-led minor). The theme: a command must
not report success for work it did not do, and the capture→replay handoff must
actually run.

### Fixed
- **`ledgermem ledger` swallowed its failure exit code
  (`fix-ledger-exit-code-swallowed`).** The command discarded
  `run_ledger`'s documented `1` (missing ledger, no turns, unknown turn, no
  rows), and `main()` returned 0 unconditionally, so a script checking status
  saw success while the error went to stderr. `ledger` now returns the code,
  `main()` propagates it, and an explicit `--turn` that does not exist reports
  "no turn #N found" (exit 1) instead of claiming the turn has no rows — the
  same false-report class as the v0.9.0 `prune` fix.
- **raw `sqlite3.ProgrammingError` on non-string trace fields
  (`fix-trace-field-type-raw-traceback`).** `read_trace` validated field
  presence and vocabulary but not types, so a turn `prompt`/`turn_key` or a row
  `content` that was an object/list reached the SQLite binder and raised
  `sqlite3.ProgrammingError` — outside capture's and replay's caught tuples —
  as a raw traceback. Those fields are now type-checked at load with a
  line-numbered `ValueError` (integer `external_id`s still accepted).
- **the piped ledger's prune hint omitted `--ledger`
  (`fix-tui-prune-hint-missing-ledger`).** `render_text` printed
  `ledgermem prune --turn N --dry-run`, which falls back to `./ledger.db`; for
  any ledger stored elsewhere it inspected the wrong database. The hint now
  carries the real path, matching the replay report's hint.
- **the capture→replay handoff failed for native exports
  (`fix-replay-native-export-source`).** `capture --source claude-mem` printed
  `next: ledgermem replay <export>`, but `replay` only read LedgerMem trace
  JSONL, so that command always failed with "invalid JSON". `replay` now takes
  the same `--source` choice and loads through `capture.load_trace`; capture's
  printed next step includes `--source`, and a native export with no sidecar
  warns that its empty prompt makes the shock number meaningless.

### Quality
- **version-lockstep test covered six of eleven surfaces
  (`quality-version-lockstep-all-surfaces`).** The site's second version field
  (`meta.content_version`), the footer tag, both README banners, and
  `docs/demo-results.json` could drift while the suite stayed green. The
  lockstep test now pins every shipped surface.

## [0.9.0] - 2026-09-22

Four correctness/copy fixes on the trace-load and prune reporting lanes, plus
one dependency hygiene change — all found by a post-ship source audit of the
v0.8.0 tag (no open issues, no feature requests; a fix-led minor).

### Fixed
- **raw AttributeError on a non-object JSON line in a trace
  (`fix-trace-jsonl-non-object-line`).** `read_trace` called `obj.get("kind")`
  on every parsed JSONL line without checking the parsed value is a JSON
  object, so a line like `[1, 2, 3]` or `"just a string"` (valid JSON, wrong
  shape) raised `AttributeError` — not in `run_replay`'s caught tuple
  (`except (ValueError, KeyError, FileNotFoundError)`) — and escaped
  `cli.main` as a raw traceback, breaking `read_trace`'s documented "raises
  `ValueError` on a malformed trace" contract. The same shape bug existed for
  a turn record whose `endpoint` was not an object (`warn_endpoint_credentials`
  calls `endpoint.get`). Both records are now type-checked at load with a
  line-numbered `ValueError`.
- **raw AttributeError on a non-object `<trace>.turn.json` sidecar
  (`fix-capture-sidecar-non-object-json`).** `capture.load_trace` parsed the
  sibling sidecar and immediately called `meta.get("prompt", "")`, so a
  sidecar whose top-level JSON is an array or scalar crashed `ledgermem
  capture` past `run_capture`'s error guard. The sidecar is now validated to
  be a JSON object, with a `ValueError` naming the path.
- **false "every retrieved row moved the output" prune report for a
  nonexistent or never-replayed turn (`fix-prune-nonexistent-turn-false-report`).**
  `ledgermem prune --turn <id>` resolved the id without checking the turn
  exists, and `inert_rows` returns `[]` for an unknown id — so a typo'd turn id
  exited 0 with "no inert rows — every retrieved row moved the output (or is
  unresolved)", a false causal claim about a turn that does not exist (and a
  misleading one for a captured-but-never-replayed turn). Prune now errors
  clearly on a missing turn (exit 1) and reports "not replayed yet" for a turn
  with no ablation results, instead of asserting unproven causality.
- **stale v0.1-era CLI copy (`fix-stale-version-copy`).** The `prune`
  `--dry-run` help text and refusal message still said "v0.1", describing a
  three-minor-old state of the product; the copy now states the current
  behavior (the constraint itself is unchanged). The README's stale claims
  (adapters "planned for v0.2", shipped delta kinds listed as unchecked
  roadmap) were already rewritten by the main-branch docs refresh that v0.9.0
  rebases onto.

### Removed
- **the unused `pyyaml` runtime dependency
  (`fix-remove-unused-pyyaml-dep`).** `pyproject.toml` declared
  `pyyaml>=6.0,<7.0` but no module in the package, tests, or docs imports it;
  every install paid for an unused package.


## [0.8.0] - 2026-09-04

One version-drift fix: the marketing site's `web/site.json` `content_version`
still read `v0.6.0` on the shipped v0.7.0 tag — the site was never refreshed
when v0.6.0 or v0.7.0 shipped (`generated_at` predated the v0.6.0 ship date),
so the one surface a visitor-facing version stamp lives on drifted a minor
behind every other version surface (VERSION / `__version__` / pyproject.toml /
`ledgermem --version` / this changelog head). A lockstep version-consistency
test now pins all six surfaces together so the drift cannot recur silently.

### Fixed
- **stale `web/site.json` `content_version` drifting a minor behind the
  shipped tag (`fix-site-content-version-drift`).** `web/site.json` shipped
  `content_version: "v0.6.0"` on the v0.7.0 tag while every other surface read
  `0.7.0`; the site's `generated_at` (2026-08-20) predated even the v0.6.0
  ship date, confirming the site was never refreshed across two minor bumps.
  `content_version` is bumped to `v0.8.0` alongside the v0.8.0 minor bump of
  VERSION / `__init__.__version__` / `pyproject.toml` / the CHANGELOG head,
  and a new single-source-of-truth lockstep test
  (`tests/test_version_lockstep.py`) asserts VERSION == `__version__` ==
  `pyproject.toml` project.version == `ledgermem --version` output ==
  `web/site.json` `content_version` (v prefix stripped) == CHANGELOG head
  entry. The test fails on the shipped v0.7.0 tag (site read v0.6.0) and passes
  after the bump, proving the drift was real and pinning it closed.

## [0.7.0] - 2026-08-25

One correctness fix on the replay error-surfacing lane: a malformed-but-JSON
replay response (null `usage` token values, a `null` choice element, or a
top-level `null` body — common for the non-OpenAI deployments LedgerMem targets)
now surfaces as a clean `ClickException`, not a raw traceback.

### Fixed
- **raw traceback on a malformed-but-JSON replay response
  (`fix-replay-parse-malformed-response-traceback`).** `ReplayClient._parse`
  had no error boundary, so a 200 body with a null `usage` field
  (`{"prompt_tokens": null}` — the key is present, so the default is NOT used)
  raised `int(None) -> TypeError`, a `null` choice element
  (`choices: [null]`) raised `AttributeError`, and a top-level `null` body
  raised `AttributeError` — none of which are subclasses of `ValueError`, so
  `run_replay`'s `except (ReplayError, ValueError)` let them escape as a raw
  Python traceback (the same broken-error-path class the v0.4.0
  `fix-replay-error-uncaught-traceback` closed, but only for `ReplayError`).
  `_parse` now wraps the response-field access in a
  `try/except (TypeError, AttributeError, KeyError, ValueError)` that re-raises
  as `ReplayError` with the response snippet, so any malformed-but-JSON
  response surfaces as the same one-line `ClickException` the v0.4.0 fix already
  produces for transport/4xx/5xx failures; the existing "no choices" `ReplayError`
  guard stays the first check and the happy-path parsing semantics are unchanged.

## [0.6.0] - 2026-08-21

Three correctness fixes on the trace/metrics error-surfacing lane plus regression
tests: surface a missing/malformed trace (and a hand-edited row missing
source/role/content) as a clean `ClickException` instead of a raw traceback,
failing fast before any endpoint call; stop `--kind token_logprob` from silently
labeling every row inert when an endpoint accepts `logprobs=True` but returns no
logprobs; and make the confidence band vary with the delta at temperature-0
instead of collapsing to a constant `1-exp(-1)`.

### Fixed
- **raw traceback on a missing/malformed trace
  (`fix-trace-load-errors-raw-traceback`).** `run_replay` called `read_trace`
  outside any error guard (the v0.4.0 `ReplayError` catch starts only at the
  ablation), and `cli.main` catches only `ClickException`/`Abort`, so
  `ledgermem replay/capture <missing-or-malformed>` aborted with a raw Python
  traceback — the same broken-error-path class the v0.4.0 `ReplayError` fix
  closed for endpoint failures. `read_trace` also copied each row verbatim with
  no field check, so a hand-edited JSONL row missing `source`/`role`/`content`
  raised a raw `KeyError` in the bulk `insert_memory_rows` AFTER the full N+1
  ablation had already run. `read_trace` now validates required row fields
  (source/role/content, with source in `MEMORY_SOURCES` and role in
  `MEMORY_ROLES`) at load time with a line-numbered message, and `run_replay`/
  `run_capture` catch `ValueError`/`KeyError`/`FileNotFoundError` around the
  trace-load call and the persist block, re-raising as `ClickException` so the
  error is a one-line message, not a traceback — and fails fast before any
  endpoint call.
- **silent all-inert ledger for `--kind token_logprob` when the endpoint
  returns no logprobs (`fix-token-logprob-silent-all-inert`).** When an endpoint
  accepts `logprobs=True` but returns `logprobs:null` / omits
  `choices[0].logprobs.content` (common for the non-OpenAI deployments LedgerMem
  targets — DeepSeek/Qwen/Kimi/GLM, vLLM/proxy configs), the parsed carrier was
  `[]`. `token_logprob_distance([], [])` returned `0.0` and `classify_delta`
  skipped the degenerate branch because the baseline was ALSO empty, so every
  ablated row read `unchanged` (inert) — a silent false-inert ledger claiming
  nothing mattered, with no warning that logprobs were never returned.
  `ablate_turn` now raises when the baseline carrier is empty for
  `token_logprob`, so `run_replay` surfaces it as a `ClickException` (the
  operator is told the endpoint returned no logprobs) instead of producing an
  all-inert ledger. The raise fires after the baseline samples and before the
  per-row N+1 ablation, so the expensive ablation does not run pointlessly.
- **confidence band collapsing to a constant `0.632` at temperature-0
  (`fix-confidence-band-degenerate-at-temp-zero`).** At the advertised
  temperature-0 / fixed-seed replay the baseline is deterministic
  (`spread == 0`), so `scale = max(margin, 1e-6)` collapsed to `margin`, making
  `margin/scale == 1` and `confidence == 1-exp(-1) ~= 0.632` for EVERY changed
  row regardless of whether the delta cleared the floor by `0.03` or `0.9`. The
  TUI / text-fallback "conf" column thus showed the same value for all causal
  rows, defeating the documented "how far above the floor" intent in exactly the
  default config the tool ships. The deterministic-baseline fallback is now an
  absolute `1.0`, so `confidence = 1-exp(-margin)` increases monotonically with
  how far above the floor the delta sits; the `spread > 0` (jittery baseline)
  path is unchanged.

### Added
- **regression tests for the v0.6.0 fixes
  (`add-regression-tests-for-v0.6.0-fixes`).** Ten tests in
  `tests/test_ablation.py` lock the fixes in: a missing/malformed trace and a row
  missing/invalid source/role/content surface as a `ClickException` (and fail
  fast at load before the client factory — and thus the N+1 ablation — is
  invoked); `--kind token_logprob` against an endpoint returning no logprobs
  raises (not silently inert), and the raise fires before the per-row ablation;
  and at `spread == 0` confidence varies with the delta margin instead of
  collapsing to the constant `1-exp(-1)`.

## [0.5.0] - 2026-08-17

Two trust-invariant fixes plus regression tests and a defense-in-depth warning:
stop `_parse` from dropping `tool_call` markers when `content` is an empty
string (a false-inert for `tool_call_diff`); strip `api_key`/`authorization`
from `endpoint_config` at the `insert_turn` chokepoint so the ledger never
persists a plaintext credential; lock both fixes in with regression tests; and
warn at capture/replay load when a trace endpoint carries an unused
credential-shaped field.

### Fixed
- **`_parse` dropping tool-call markers on empty-string content
  (`fix-replay-client-empty-content-drops-tool-calls`).** `_parse` only
  rendered `tool_call:<name>` markers into `ChatResult.text` when
  `message.get("content") is None`. Endpoints that return `"content": ""`
  (empty string, not null) alongside `tool_calls` — a shape several non-OpenAI
  proxies / vLLM-style servers LedgerMem targets (DeepSeek/Qwen/Kimi/GLM,
  Claude Code/Codex proxies) emit — skipped the branch, so `ChatResult.text`
  stayed `""`. For `--kind tool_call_diff`, `_tool_call_names("")` returned
  `[]` for BOTH the baseline and the ablated run, so `tool_call_diff_distance`
  hit the `if not na and not nb: return 0.0` branch and the row was labeled
  `unchanged` (inert) even though the tool call actually changed — the exact
  false-inert the ledger exists to prevent. The guard is now `if not text:` so
  an empty-string content is treated the same as null; the no-tool-call path
  still falls back to `""` via `"\n".join([])`, so degenerate-detection is
  unchanged for genuinely empty replies.
- **plaintext `api_key`/`authorization` persisted in `turn.endpoint_config`
  (`fix-ledger-persists-trace-api-key`).** `run_replay` built the persisted
  endpoint as `dict(parsed.endpoint or {})` and only updated seed/temperature/
  base_url/model — never removing `api_key` — and `capture.persist_trace`
  passed `trace.endpoint` through unfiltered, so a trace whose endpoint block
  carried a copy-pasted `api_key` leaked verbatim into the SQLite
  `turn.endpoint_config` column, violating the `to_endpoint_dict` "never stores
  the credential" invariant. `LedgerStore.insert_turn` (the single chokepoint)
  now filters `endpoint_config` to the allow-listed `to_endpoint_dict` key set
  (base_url/model/seed/temperature) before `json.dumps`, so no caller — current
  or future — can persist a credential.

### Added
- **regression tests for the v0.5.0 fixes
  (`add-regression-tests-for-v0.5.0-fixes`).** Two mutation-catching tests
  lock the fixes in: `tests/test_ablation.py` asserts `content=""` +
  `tool_calls=[{function:{name:"read-file"}}]` renders the `tool_call:read-file`
  marker into `ChatResult.text` and that a `write-dir` variant yields a non-zero
  `tool_call_diff_distance` (and that a genuinely-empty reply still reads
  `degenerate`); `tests/test_store.py` asserts a trace endpoint carrying
  `api_key="sk-SECRET"` + a stray `authorization` has neither key in the
  persisted `turn.endpoint_config` while the allow-listed keys survive.
- **trace-endpoint credential preflight warning
  (`add-trace-endpoint-credential-preflight-warning`).** The store-boundary
  strip is silent, so a user who copy-pasted a working config block into a
  trace `endpoint` is shipping a credential that is both unused for replay
  (the key is read from `LEDGERMEM_API_KEY`, never from the trace) and about
  to be dropped. `capture.persist_trace` and `ablation.run_replay` now emit a
  one-line stderr warning naming the offending field and pointing at
  `LEDGERMEM_API_KEY` (defense in depth on top of the silent strip).

## [0.4.0] - 2026-08-14

Three correctness fixes plus one onboarding feature: surface endpoint failures
as a clean `ClickException` instead of a raw `ReplayError` traceback; make the
`token_logprob` noise floor order-invariant; stop `tool_call_diff` from
truncating hyphenated/dotted tool names (a false-inert); and ship the native
claude-mem adapter as its own module so a user runs `ledgermem capture
--source claude-mem` directly against their `export.json` with no hand-transform.

### Fixed
- **uncaught `ReplayError` traceback in `run_replay`
  (`fix-replay-error-uncaught-traceback`).** `run_replay`'s try/finally only
  closed the client, with no `except` for `ReplayError`, so any 4xx/5xx/timeout
  from a real OpenAI-compatible endpoint (bad API key, unreachable `base_url`,
  a non-OpenAI endpoint that rejects the `seed` field) propagated as a raw
  `RuntimeError` traceback — exactly the broken error path the demo's mock
  endpoint hides. `run_replay` now catches `ReplayError` and re-raises it as
  `click.ClickException(str(exc))` so `ledgermem replay` prints a one-line
  failure naming the endpoint/status; the `finally` client close is preserved.
- **order-variant `token_logprob` noise floor
  (`fix-token-logprob-noise-floor-asymmetry`).** The noise floor reused the
  DIRECTIONAL `token_logprob_distance` for baseline-vs-baseline pairwise
  deltas, so identical baselines yielded a ~6x-different floor purely from
  sample indexing (decreasing-confidence order read a real floor;
  increasing-confidence order collapsed to the `0.02` min floor because every
  pair's drop was `<= 0`) — undermining the m1 falsifier separability claim
  for the v0.3.0 headliner `token_logprob` kind. The floor's pairwise delta is
  now symmetric (`max(d(a,b), d(b,a))`); `token_logprob_distance` stays
  directional for the ablation delta itself, and the string kinds are
  unaffected.
- **`tool_call_diff` regex truncating hyphenated/dotted names
  (`fix-tool-call-diff-regex-truncation`).** `_tool_call_names` extracted names
  with `re.findall(r"tool_call:(\w+)", text)`, and `\w+` stops at the first
  non-word char, so `read-file` captured as `read` and `write.file` as `write`
  — two DIFFERENT tools (`read-file` vs `read-dir`) collided, the diff read
  `0.0`, and the row was labeled `unchanged` (inert) even though it changed the
  tool call (a false-inert, the exact misclassification the ledger exists to
  prevent). The capture class is broadened to `[A-Za-z0-9_.\-]+` so hyphenated
  and dotted names (DeepSeek/Qwen/Kimi/GLM, Claude Code/Codex proxies) round-trip
  intact through render -> extract.

### Added
- **native claude-mem adapter (`ship-native-adapter-claude-mem-or-mem0`).** The
  native claude-mem adapter now ships as its own module
  (`ledgermem/adapters/claude_mem.py`) implementing
  `adapters/base.MemoryAdapter`, so a user runs `ledgermem capture
  ./export.json --source claude-mem` directly against their store with NO
  hand-transform into the generic JSONL trace format — the largest first-use
  friction. The generic JSONL adapter still ships for any unadapted store; this
  supersedes the v0.1 out-of-scope deferral of native adapters (mem0 and
  other-store native adapters remain deferred).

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

[Unreleased]: https://github.com/SuperMarioYL/ledgermem/compare/v0.5.0...HEAD
[0.11.0]: https://github.com/SuperMarioYL/ledgermem/releases/tag/v0.11.0
[0.5.0]: https://github.com/SuperMarioYL/ledgermem/releases/tag/v0.5.0
[0.4.0]: https://github.com/SuperMarioYL/ledgermem/releases/tag/v0.4.0
[0.3.0]: https://github.com/SuperMarioYL/ledgermem/releases/tag/v0.3.0
[0.2.0]: https://github.com/SuperMarioYL/ledgermem/releases/tag/v0.2.0
[0.1.0]: https://github.com/SuperMarioYL/ledgermem/releases/tag/v0.1.0
