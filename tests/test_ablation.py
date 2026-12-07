"""Tests for metrics classification + the leave-one-out ablation engine.

Everything here runs OFFLINE: the replay client is a deterministic stub that
maps a message set to canned output text, so no network / API key is needed.
The stub is built so that removing a *relevant* memory row changes the output
(``changed``) while removing *dead-weight* rows leaves it identical
(``unchanged``) — which is exactly the shock-number logic under test.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import click
import pytest

from ledgermem import ablation
from ledgermem.adapters.jsonl import Trace, read_trace
from ledgermem.metrics import (
    DEFAULT_MIN_FLOOR,
    DELTA_METRICS,
    NoiseFloor,
    classify_delta,
    compute_delta,
    multi_sample_verdict,
    noise_floor,
    tool_call_diff_distance,
    token_logprob_distance,
)
from ledgermem.replay_client import ChatResult, ReplayConfig, ReplayError
from ledgermem.store import DELTA_KINDS, LedgerStore

FIXTURE = Path(__file__).parent / "fixtures" / "sample_turn.jsonl"

# Substrings that mark a row as *causally relevant* to the sample turn
# ("add a rate limiter to the /login endpoint").
RELEVANT_MARKERS = ("rate-limit", "slowapi", "/login endpoint", "@limiter.limit")


def _row_is_relevant(content: str) -> bool:
    low = content.lower()
    return any(m.lower() in low for m in RELEVANT_MARKERS)


class StubClient:
    """Deterministic replay stub.

    The 'answer' the model would give depends only on which relevant rows are in
    context. Baseline (all rows present) → the full answer. Remove a relevant
    row → a materially shorter/different answer (the model 'forgets' that fact).
    Remove an irrelevant row → byte-identical to baseline (no influence).
    """

    def __init__(self) -> None:
        self.calls = 0

    def complete(self, messages: list[dict[str, str]]) -> ChatResult:
        self.calls += 1
        system = next((m["content"] for m in messages if m["role"] == "system"), "")
        relevant_present = [
            line
            for line in system.splitlines()
            if _row_is_relevant(line)
        ]
        # Output text is fully determined by the set of relevant facts present,
        # so it is deterministic (zero decoding noise) — the ideal replay case.
        parts = ["To rate-limit /login:"]
        for line in relevant_present:
            parts.append(line.strip())
        text = "\n".join(parts)
        return ChatResult(
            text=text,
            prompt_tokens=0,
            completion_tokens=0,
            total_tokens=0,
            model="stub",
            finish_reason="stop",
            raw={},
        )


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------


def test_noise_floor_deterministic_baseline() -> None:
    floor = noise_floor(["same", "same", "same"])
    assert floor.mean == 0.0
    assert floor.spread == 0.0
    # Collapses to the absolute min floor when the baseline is perfectly stable.
    assert floor.value == pytest.approx(0.02)


def test_classify_changed_vs_unchanged() -> None:
    floor = NoiseFloor(mean=0.0, spread=0.0, value=0.02, samples=3)
    changed = classify_delta("hello world", "totally different text", floor)
    assert changed.verdict == "changed"
    assert changed.delta_score > 0.02
    unchanged = classify_delta("hello world", "hello world", floor)
    assert unchanged.verdict == "unchanged"
    assert unchanged.delta_score == 0.0


def test_classify_degenerate_output() -> None:
    floor = NoiseFloor(mean=0.0, spread=0.0, value=0.02, samples=3)
    result = classify_delta("a real baseline answer", "   ", floor)
    assert result.verdict == "degenerate"


def test_multi_sample_rejects_single_noisy_flip() -> None:
    floor = NoiseFloor(mean=0.0, spread=0.0, value=0.02, samples=3)
    baseline = "the answer is 42"
    # 3 of 4 re-runs are identical (inert); one is a fluke change. Default
    # changed_fraction=0.5 → still 'unchanged' (only 1/4 changed).
    samples = [baseline, baseline, "wildly different", baseline]
    verdict = multi_sample_verdict(baseline, samples, floor)
    assert verdict.verdict == "unchanged"


# ---------------------------------------------------------------------------
# ablation engine
# ---------------------------------------------------------------------------


def test_ablate_turn_separates_causal_from_inert() -> None:
    trace = read_trace(FIXTURE)
    client = StubClient()
    baseline, floor, results = ablation.ablate_turn(
        trace, client, baseline_samples=3
    )
    assert baseline.startswith("To rate-limit /login:")
    # Perfectly deterministic baseline → floor at the absolute minimum.
    assert floor.spread == 0.0

    verdicts = {}
    for idx, result, _ in results:
        verdicts[trace.rows[idx]["external_id"]] = result.verdict

    # The three relevant rows (rate-limit convention, /login endpoint, the
    # "rate limiting + validation" prompt, and the summary that carries
    # @limiter.limit) should be 'changed'; the dead weight should be 'unchanged'.
    assert verdicts["obs-101"] == "changed"   # slowapi limiter convention
    assert verdicts["obs-102"] == "changed"   # /login endpoint fact
    # Clearly irrelevant rows are inert.
    assert verdicts["obs-103"] == "unchanged"  # tailwind palette
    assert verdicts["mem-301"] == "unchanged"  # pytest preference
    assert verdicts["mem-302"] == "unchanged"  # staging db


def test_shock_line_counts_inert_rows() -> None:
    trace = read_trace(FIXTURE)
    _, _, results = ablation.ablate_turn(trace, StubClient(), baseline_samples=3)
    counts = ablation.summarize(results)
    line = ablation.shock_line(results)
    assert f"{counts['unchanged']} of {len(results)}" in line
    assert "never mattered" in line
    # At least a few of the 7 rows are dead weight.
    assert counts["unchanged"] >= 3


def test_run_replay_persists_and_prunes(tmp_path: Path) -> None:
    ledger_path = str(tmp_path / "ledger.db")

    def factory(trace: Trace, seed: int, temperature: float) -> StubClient:
        return StubClient()

    turn_id = ablation.run_replay(
        trace=str(FIXTURE),
        ledger_path=ledger_path,
        seed=42,
        temperature=0.0,
        baseline_samples=3,
        client_factory=factory,
    )

    store = LedgerStore.open(ledger_path)
    try:
        # Every retrieved row got an influence record.
        trace = read_trace(FIXTURE)
        influence = store.get_influence(turn_id)
        assert len(influence) == len(trace.rows)

        # The ledger join is queryable and sorted causal-first.
        ledger = store.get_ledger(turn_id)
        assert len(ledger) == len(trace.rows)
        assert ledger[0]["verdict"] == "changed"

        # inert_rows surfaces exactly the 'unchanged' rows for prune --dry-run.
        inert = store.inert_rows(turn_id)
        assert len(inert) >= 3
        assert all(
            not _row_is_relevant(r.content) for r in inert
        ), "an inert row was actually relevant — the ablation mislabeled it"
    finally:
        store.close()


def test_run_prune_dry_run_only(tmp_path: Path) -> None:
    ledger_path = str(tmp_path / "ledger.db")
    ablation.run_replay(
        trace=str(FIXTURE),
        ledger_path=ledger_path,
        baseline_samples=3,
        client_factory=lambda t, s, temp: StubClient(),
    )
    inert = ablation.run_prune(ledger_path=ledger_path, dry_run=True)
    assert len(inert) >= 3
    # Non-dry-run is refused in v0.1 (report only, never writes back).
    import click

    with pytest.raises(click.ClickException):
        ablation.run_prune(ledger_path=ledger_path, dry_run=False)


# ---------------------------------------------------------------------------
# v0.2 — delta_kind vocabulary alignment (fix-delta-kind-vocabulary)
# ---------------------------------------------------------------------------


def test_delta_kind_vocabulary_is_consistent() -> None:
    """Every store-accepted delta_kind is implemented in metrics."""
    assert set(DELTA_KINDS) == set(DELTA_METRICS)
    # token_set_jaccard is now persistable (was rejected by the store before).
    assert "token_set_jaccard" in DELTA_KINDS
    # token_logprob is a known kind — it raises a clear message, not "unknown".
    assert "token_logprob" in DELTA_METRICS


def test_tool_call_diff_metric() -> None:
    # Same tool calls in a different order -> a real (non-zero) delta.
    a = "tool_call:read_file\nthing around it"
    b = "tool_call:write_file\nmore wording"
    assert tool_call_diff_distance(a, b) == 1.0
    # Identical tool-call sequences with different surrounding prose -> 0.
    assert tool_call_diff_distance("prose tool_call:x more", "other tool_call:x words") == 0.0
    # No tool calls in either -> 0 (does not read as degenerate).
    assert tool_call_diff_distance("plain text", "other plain text") == 0.0


def test_token_logprob_raises_clear_message() -> None:
    with pytest.raises(ValueError) as exc:
        token_logprob_distance("a", "b")
    assert "logprobs" in str(exc.value)
    assert "edit_distance" in str(exc.value)
    # The message names the usable alternatives, not "unknown metric".
    assert "unknown metric" not in str(exc.value)


def test_run_replay_with_token_set_jaccard_kind_persists(tmp_path: Path) -> None:
    ledger_path = str(tmp_path / "ledger.db")
    ablation.run_replay(
        trace=str(FIXTURE),
        ledger_path=ledger_path,
        baseline_samples=3,
        kind="token_set_jaccard",
        client_factory=lambda t, s, temp: StubClient(),
    )
    store = LedgerStore.open(ledger_path)
    try:
        turn = store.list_turns()[-1]
        influence = store.get_influence(turn.id)
        assert influence  # persisted
        assert all(i.delta_kind == "token_set_jaccard" for i in influence)
    finally:
        store.close()


# ---------------------------------------------------------------------------
# v0.2 — replay config fidelity (fix-replay-config-fidelity)
# ---------------------------------------------------------------------------


def test_run_replay_persists_used_seed_not_trace_seed(tmp_path: Path) -> None:
    """The ledger records the seed the replay actually used, not the trace's."""
    trace = read_trace(FIXTURE)
    # Trace fixture carries endpoint.seed = 42; capture a copy with seed=7 baked in.
    poisoned = ablation.Trace(
        prompt=trace.prompt,
        rows=trace.rows,
        endpoint={**trace.endpoint, "seed": 7, "temperature": 0.0},
        turn_key=trace.turn_key,
    )
    poisoned_path = tmp_path / "poisoned.jsonl"
    from ledgermem.adapters.jsonl import write_trace

    write_trace(poisoned, poisoned_path)

    ledger_path = str(tmp_path / "ledger.db")
    ablation.run_replay(
        trace=str(poisoned_path),
        ledger_path=ledger_path,
        seed=42,            # CLI seed (what the default factory + stub use)
        temperature=0.0,
        baseline_samples=3,
        client_factory=lambda t, s, temp: StubClient(),  # stub has no .config
    )
    store = LedgerStore.open(ledger_path)
    try:
        turn = store.list_turns()[-1]
        # Persisted seed is the one used (42), not the trace's stale 7.
        assert turn.endpoint_config["seed"] == 42
        assert turn.endpoint_config["temperature"] == 0.0
    finally:
        store.close()


class _FakeConfigClient:
    """A stub that exposes a real resolved config (covers the resolved path)."""

    def __init__(self, cfg: ReplayConfig) -> None:
        self.config = cfg

    def complete(self, messages: list[dict[str, str]]) -> ChatResult:
        return ChatResult(
            text="ok",
            prompt_tokens=0,
            completion_tokens=0,
            total_tokens=0,
            model="stub",
            finish_reason="stop",
            raw={},
        )


def test_run_replay_prefers_resolved_config_seed(tmp_path: Path) -> None:
    """When the client exposes a resolved config, its seed is persisted."""
    ledger_path = str(tmp_path / "ledger.db")
    cfg = ReplayConfig(base_url="https://x/v1", model="m", seed=99, temperature=0.0)
    ablation.run_replay(
        trace=str(FIXTURE),
        ledger_path=ledger_path,
        seed=42,  # CLI seed; the resolved config overrides it for persistence
        temperature=0.0,
        baseline_samples=3,
        client_factory=lambda t, s, temp: _FakeConfigClient(cfg),
    )
    store = LedgerStore.open(ledger_path)
    try:
        turn = store.list_turns()[-1]
        assert turn.endpoint_config["seed"] == 99  # resolved config wins
        assert turn.endpoint_config["temperature"] == 0.0
    finally:
        store.close()


# ---------------------------------------------------------------------------
# v0.2 — CLI exposes --kind and --ablation-samples (feat-replay-cli-kind-and-samples)
# ---------------------------------------------------------------------------


def test_replay_cli_threads_kind_and_ablation_samples(monkeypatch, tmp_path: Path) -> None:
    from click.testing import CliRunner

    from ledgermem import cli

    captured: dict = {}

    def fake_run_replay(**kwargs: object) -> int:
        captured.update(kwargs)
        return 1

    monkeypatch.setattr(ablation, "run_replay", fake_run_replay)
    runner = CliRunner()
    result = runner.invoke(
        cli.cli,
        [
            "replay",
            str(FIXTURE),
            "--kind",
            "token_set_jaccard",
            "--ablation-samples",
            "2",
            "--baseline-samples",
            "2",
            "--ledger",
            str(tmp_path / "x.db"),
        ],
    )
    assert result.exit_code == 0, result.output
    assert captured["kind"] == "token_set_jaccard"
    assert captured["ablation_samples"] == 2
    assert captured["baseline_samples"] == 2


# ---------------------------------------------------------------------------
# v0.3.0 — fix-replay-turn-key-unique-crash + complete-token-logprob-delta-kind
# ---------------------------------------------------------------------------


def test_run_replay_twice_on_keyed_trace_is_idempotent(tmp_path: Path) -> None:
    """Replay x2 on the SAME keyed ledger must not crash and must not stack rows.

    Regression for the turn_key UNIQUE crash: the sample fixture carries
    ``turn_key="sample-claude-code-turn-001"``, so a second ``replay`` against
    the same ledger used to raise ``sqlite3.IntegrityError: UNIQUE constraint
    failed: turn.turn_key`` (capture->replay and the iterate loop both hit it).
    With ``INSERT OR REPLACE`` the second run replaces the turn
    (cascade-dropping its rows + influence) and re-inserts, so the row count
    stays correct (one run's worth, not two stacked).
    """
    ledger_path = str(tmp_path / "ledger.db")

    turn_id_1 = ablation.run_replay(
        trace=str(FIXTURE),
        ledger_path=ledger_path,
        baseline_samples=3,
        client_factory=lambda t, s, temp: StubClient(),
    )
    # Second replay on the SAME keyed ledger must not raise (the crash site).
    turn_id_2 = ablation.run_replay(
        trace=str(FIXTURE),
        ledger_path=ledger_path,
        baseline_samples=3,
        client_factory=lambda t, s, temp: StubClient(),
    )

    trace = read_trace(FIXTURE)
    store = LedgerStore.open(ledger_path)
    try:
        # The keyed turn was replaced (not duplicated): one turn row for the key.
        keyed = [t for t in store.list_turns() if t.turn_key == trace.turn_key]
        assert len(keyed) == 1
        assert keyed[0].id == turn_id_2
        # Memory rows + influence reflect ONE run, not two stacked runs.
        assert len(store.get_memory_rows(turn_id_2)) == len(trace.rows)
        assert len(store.get_influence(turn_id_2)) == len(trace.rows)
        # The old turn's rows are gone (cascade-dropped), not lingering.
        assert store.get_memory_rows(turn_id_1) == []
        assert store.get_influence(turn_id_1) == []
    finally:
        store.close()


class LogprobStubClient:
    """Deterministic replay stub that returns per-token logprobs.

    Records the overrides each ``complete()`` was called with so a test can
    assert that ``--kind token_logprob`` asked the client for logprobs. The
    logprobs are identical across calls (deterministic baseline -> the noise
    floor collapses), which is enough to exercise the token_logprob delta path
    end to end without a network.
    """

    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def complete(
        self, messages: list[dict[str, str]], **overrides: object
    ) -> ChatResult:
        self.calls.append(dict(overrides))
        return ChatResult(
            text="To rate-limit /login:\nuse slowapi Limiter",
            prompt_tokens=0,
            completion_tokens=0,
            total_tokens=0,
            model="stub",
            finish_reason="stop",
            raw={},
            logprobs=[
                {"token": "To", "logprob": -0.1},
                {"token": " rate", "logprob": -0.2},
                {"token": "-limit", "logprob": -0.3},
            ],
        )


def test_ablate_turn_token_logprob_requests_logprobs_and_computes() -> None:
    """With --kind token_logprob the client is asked for logprobs and the delta is real.

    The v0.2 stub raised "requires logprobs in the replay response"; v0.3 makes
    the kind real: ablate_turn passes ``logprobs=True`` (+ ``top_logprobs``) on
    every completion and computes a per-token logprob delta (no raise).
    """
    trace = read_trace(FIXTURE)
    spy = LogprobStubClient()
    baseline, floor, results = ablation.ablate_turn(
        trace, spy, baseline_samples=3, kind="token_logprob"
    )
    # Every completion (baseline + one per ablated row) requested logprobs.
    assert spy.calls, "ablation never called the client"
    assert all(c.get("logprobs") is True for c in spy.calls), spy.calls
    assert all(c.get("top_logprobs") == 1 for c in spy.calls)
    # It did NOT raise (the v0.2 path did); it computed real deltas.
    assert len(results) == len(trace.rows)
    for _idx, result, text in results:
        assert result.kind == "token_logprob"
        assert 0.0 <= result.delta_score <= 1.0
        # The persisted ablated_output carrier is the assistant text, not logprobs.
        assert isinstance(text, str)
        assert text.startswith("To rate-limit")
    # Identical logprobs across a deterministic baseline -> floor collapses.
    assert floor.spread == 0.0
    assert floor.value == pytest.approx(0.02)


def test_run_replay_with_token_logprob_kind_persists(tmp_path: Path) -> None:
    """run_replay --kind token_logprob persists influence with text ablated_output."""
    ledger_path = str(tmp_path / "ledger.db")
    ablation.run_replay(
        trace=str(FIXTURE),
        ledger_path=ledger_path,
        baseline_samples=3,
        kind="token_logprob",
        client_factory=lambda t, s, temp: LogprobStubClient(),
    )
    store = LedgerStore.open(ledger_path)
    try:
        turn = store.list_turns()[-1]
        influence = store.get_influence(turn.id)
        assert influence  # persisted
        assert all(i.delta_kind == "token_logprob" for i in influence)
        # The influence TEXT column holds the assistant text, never a logprob list.
        assert all(isinstance(i.ablated_output, str) for i in influence)
    finally:
        store.close()


def test_replay_client_requests_and_surfaces_logprobs() -> None:
    """With logprobs=True the client requests logprobs and surfaces them on ChatResult.

    The wire-level half of complete-token-logprob-delta-kind: the replay client
    must put ``logprobs``/``top_logprobs`` in the request body AND parse
    ``choices[0].logprobs.content`` onto ``ChatResult.logprobs`` so the
    token_logprob delta has something to read.
    """
    import httpx

    from ledgermem.replay_client import ReplayClient, ReplayConfig

    captured: dict[str, object] = {}

    def handler(request: "httpx.Request") -> "httpx.Response":
        captured["payload"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {"content": "hello world"},
                        "logprobs": {
                            "content": [
                                {"token": "hello", "logprob": -0.1},
                                {"token": " world", "logprob": -0.2},
                            ]
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 2,
                    "completion_tokens": 2,
                    "total_tokens": 4,
                },
                "model": "stub-model",
            },
        )

    client = ReplayClient(
        ReplayConfig(
            base_url="https://x.example/v1", model="m", seed=42, temperature=0.0
        ),
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    try:
        res = client.complete(
            [{"role": "user", "content": "hi"}],
            logprobs=True,
            top_logprobs=1,
        )
    finally:
        client.close()

    # The client requested logprobs in the payload...
    assert captured["payload"]["logprobs"] is True
    assert captured["payload"]["top_logprobs"] == 1
    # ...and surfaced the parsed logprobs on the result.
    assert res.logprobs == [
        {"token": "hello", "logprob": -0.1},
        {"token": " world", "logprob": -0.2},
    ]
    assert res.text == "hello world"


# ---------------------------------------------------------------------------
# v0.4.0 — fix-replay-error-uncaught-traceback
# ---------------------------------------------------------------------------


class _ReplayErrorClient:
    """A replay client whose ``complete()`` always raises ``ReplayError``.

    Regression for fix-replay-error-uncaught-traceback: ``run_replay``'s
    try/finally only closed the client, with no ``except`` for ``ReplayError``,
    so any 4xx/5xx/timeout from a real OpenAI-compatible endpoint propagated as a
    raw ``RuntimeError`` traceback (the demo's mock endpoint hides this exact
    failure path). ``run_replay`` now catches ``ReplayError`` and re-raises it as
    ``click.ClickException(str(exc))`` so the CLI prints a one-line failure
    naming the endpoint/status; the ``finally`` client close is preserved.
    """

    def __init__(self) -> None:
        self.closed = False

    def complete(
        self, messages: list[dict[str, str]], **overrides: object
    ) -> ChatResult:
        raise ReplayError(
            "endpoint https://x.example/v1/chat/completions returned 401: bad key"
        )

    def close(self) -> None:
        self.closed = True


def test_run_replay_surfaces_replay_error_as_clickexception(tmp_path: Path) -> None:
    """A ReplayError surfaces as a clean ClickException, never a raw traceback,
    and the client is still closed (the ``finally`` block is preserved)."""
    raising = _ReplayErrorClient()
    with pytest.raises(click.ClickException) as exc_info:
        ablation.run_replay(
            trace=str(FIXTURE),
            ledger_path=str(tmp_path / "ledger.db"),
            baseline_samples=3,
            client_factory=lambda t, s, temp: raising,
        )
    # The one-line message names the endpoint failure (status + url), not a
    # Python traceback. The raw ReplayError must NOT escape to the CLI.
    msg = str(exc_info.value.message)
    assert "401" in msg
    assert "https://x.example/v1" in msg
    # The finally block still closed the client (no resource leak on failure).
    assert raising.closed is True


# ---------------------------------------------------------------------------
# v0.4.0 — fix-token-logprob-noise-floor-asymmetry
# ---------------------------------------------------------------------------


def test_token_logprob_noise_floor_is_order_invariant() -> None:
    """The token_logprob noise floor must be invariant to baseline sample order.

    Regression for fix-token-logprob-noise-floor-asymmetry: the floor reused the
    DIRECTIONAL ``token_logprob_distance`` for baseline-vs-baseline pairwise
    deltas, so identical baselines yielded a ~6x-different floor purely from
    sample indexing (decreasing-confidence order read a real floor; increasing
    order collapsed to the 0.02 min floor because every pair's drop was <= 0).
    The floor's pairwise delta is now symmetric (``max(d(a,b), d(b,a))``) so the
    threshold is order-invariant, while ``token_logprob_distance`` stays
    directional for the ablation delta itself (verified below).
    """
    # Three single-token baselines; means -0.1 / -0.2 / -0.3 (more negative =
    # less confident). Same data, two index orders.
    decreasing = [[-0.1], [-0.2], [-0.3]]  # most-confident first
    increasing = [[-0.3], [-0.2], [-0.1]]  # least-confident first (same set)
    floor_dec = noise_floor(decreasing, kind="token_logprob")
    floor_inc = noise_floor(increasing, kind="token_logprob")
    # Same data, different order -> identical floor (order-invariant).
    assert floor_dec.value == pytest.approx(floor_inc.value)
    # The floor is NOT collapsed to the 0.02 min floor: the buggy increasing
    # order read 0.0 (-> min floor) while decreasing read a real ~0.124 mean.
    assert floor_dec.value > DEFAULT_MIN_FLOOR
    assert floor_inc.value > DEFAULT_MIN_FLOOR


def test_token_logprob_distance_stays_directional_for_ablation_delta() -> None:
    """The ablation delta itself stays directional after the floor fix.

    Guards the other half of fix-token-logprob-noise-floor-asymmetry: only the
    noise FLOOR was symmetrized. ``token_logprob_distance`` (used by
    ``classify_delta`` for the ablation delta) must still read 0.0 when the
    ablated run is MORE confident than the baseline (drop <= 0 = inert), so an
    ablated row that boosted confidence is never falsely flagged causal.
    """
    baseline = [-0.2]  # one-token carrier, mean -0.2
    more_confident = [-0.1]  # mean -0.1 -> drop = -0.1 -> 0.0 (inert)
    less_confident = [-0.3]  # mean -0.3 -> drop = +0.1 -> real delta
    assert token_logprob_distance(baseline, more_confident) == 0.0
    assert token_logprob_distance(baseline, less_confident) > 0.0


# ---------------------------------------------------------------------------
# v0.4.0 — fix-tool-call-diff-regex-truncation
# ---------------------------------------------------------------------------


def test_tool_call_names_keep_hyphenated_and_dotted_names() -> None:
    """The tool-call name capture must not truncate hyphenated/dotted names.

    Regression for fix-tool-call-diff-regex-truncation: ``\\w+`` stopped at the
    first non-word char, so ``tool_call:read-file`` captured as ``read`` and
    ``tool_call:write.file`` as ``write`` — verbatim endpoint-returned names
    (DeepSeek/Qwen/Kimi/GLM, Claude Code/Codex proxies use hyphens/dots) got
    mangled. The broadened capture class ``[A-Za-z0-9_.\\-]+`` round-trips them
    intact through render -> extract.
    """
    from ledgermem.metrics import _tool_call_names

    text = "tool_call:read-file\ntool_call:write.file\ntool_call:list_dir"
    assert _tool_call_names(text) == ["read-file", "write.file", "list_dir"]


def test_tool_call_diff_does_not_false_inert_on_hyphenated_collision() -> None:
    """Two DIFFERENT hyphenated tools that share a prefix must not read as inert.

    Regression for fix-tool-call-diff-regex-truncation: ``read-file`` and
    ``read-dir`` both truncated to ``read`` under ``\\w+``, so
    ``tool_call_diff_distance`` returned 0.0 and the row was labeled
    ``unchanged`` (inert) even though the tool call *did* change — the exact
    false-inert the ledger exists to prevent. The broadened capture class keeps
    the full names, so the diff is real (1.0).
    """
    a = "tool_call:read-file"
    b = "tool_call:read-dir"
    # Before the fix this was 0.0 (a false inert); now the distinct names survive.
    assert tool_call_diff_distance(a, b) == 1.0


# ---------------------------------------------------------------------------
# v0.5.0 — fix-replay-client-empty-content-drops-tool-calls
# ---------------------------------------------------------------------------


def _tool_call_message(content: str | None, name: str | None) -> dict:
    """Build a choices[0].message carrying optional content + one tool call.

    Mirrors the wire shape of non-OpenAI proxies / vLLM-style servers that emit
    ``content: ""`` (or ``null``) alongside ``tool_calls``.
    """
    message: dict[str, object] = {"content": content}
    if name is not None:
        message["tool_calls"] = [
            {"id": "call_1", "type": "function", "function": {"name": name}}
        ]
    return {"choices": [{"message": message, "finish_reason": "tool_calls"}], "usage": {}}


def test_parse_renders_tool_call_markers_for_empty_string_content() -> None:
    """content="" (not just None) must render the tool_call:<name> marker.

    Regression for fix-replay-client-empty-content-drops-tool-calls: ``_parse``
    only rendered the markers when ``content is None``, so endpoints that
    return ``content: ""`` alongside ``tool_calls`` (DeepSeek/Qwen/Kimi/GLM,
    Claude Code/Codex proxies) skipped the branch and ``ChatResult.text``
    stayed ``""``. ``tool_call_diff_distance`` then read ``[]`` for BOTH the
    baseline and the ablated run and returned ``0.0`` — a false inert for the
    exact metric the ledger exists to make trustworthy. The guard is now
    ``if not text:`` so an empty string is treated the same as null.
    """
    from ledgermem.replay_client import ReplayClient

    read = ReplayClient._parse(_tool_call_message("", "read-file"))
    write = ReplayClient._parse(_tool_call_message("", "write-dir"))
    # Markers ARE rendered into text for empty-string content (not dropped).
    assert read.text == "tool_call:read-file"
    assert write.text == "tool_call:write-dir"
    # A real tool-call change reads as a non-zero diff. Before the fix both
    # texts were "" -> _tool_call_names("") == [] for both sides -> 0.0 (inert).
    assert tool_call_diff_distance(read.text, write.text) == 1.0

    # The None-content path still renders the markers (non-regression).
    none_content = ReplayClient._parse(_tool_call_message(None, "read-file"))
    assert none_content.text == "tool_call:read-file"

    # The genuinely-empty path (no tool_calls) still yields "" -> degenerate,
    # so degenerate-detection is unchanged for truly empty replies.
    blank = ReplayClient._parse(_tool_call_message("", None))
    assert blank.text == ""
    floor = NoiseFloor(mean=0.0, spread=0.0, value=0.02, samples=3)
    assert classify_delta("a real baseline", blank.text, floor).verdict == "degenerate"


def test_tool_call_diff_false_inerts_on_empty_content_before_fix() -> None:
    """The exact false-inert the v0.5.0 fix removes, stated as a delta check.

    Two empty-content + tool-call replies that call DIFFERENT tools must NOT
    read as a 0.0 (inert) delta. Before the fix both parsed to ``""`` and
    ``tool_call_diff_distance("", "")`` returned ``0.0``; with the markers
    rendered the distinct tool names survive and the diff is maximal.
    """
    from ledgermem.replay_client import ReplayClient

    a = ReplayClient._parse(_tool_call_message("", "read-file")).text
    b = ReplayClient._parse(_tool_call_message("", "write-dir")).text
    assert a != b
    assert tool_call_diff_distance(a, b) > 0.0


# ---------------------------------------------------------------------------
# v0.5.0 — add-trace-endpoint-credential-preflight-warning
# ---------------------------------------------------------------------------


def test_run_replay_warns_and_strips_credential_in_trace_endpoint(
    tmp_path: Path, capsys
) -> None:
    """run_replay warns when the trace endpoint carries an unused credential.

    Regression for add-trace-endpoint-credential-preflight-warning: the silent
    store-boundary strip (fix-ledger-persists-trace-api-key) guarantees no
    credential is persisted, but a user who copy-pasted a working config block
    into the trace is shipping an unused (and about-to-be-dropped) key. The
    trace-load path now emits a one-line stderr warning naming the field and
    pointing at ``LEDGERMEM_API_KEY``; the credential is still stripped from the
    persisted ledger.
    """
    base = read_trace(FIXTURE)
    poisoned = Trace(
        prompt=base.prompt,
        rows=base.rows,
        endpoint={
            **base.endpoint,
            "api_key": "sk-SECRET",
            "authorization": "Bearer sk-OTHER",
        },
        turn_key=base.turn_key,
    )
    poisoned_path = tmp_path / "poisoned.jsonl"
    from ledgermem.adapters.jsonl import write_trace

    write_trace(poisoned, poisoned_path)

    ablation.run_replay(
        trace=str(poisoned_path),
        ledger_path=str(tmp_path / "ledger.db"),
        baseline_samples=3,
        client_factory=lambda t, s, temp: StubClient(),
    )

    err = capsys.readouterr().err
    assert "api_key" in err
    assert "authorization" in err
    assert "LEDGERMEM_API_KEY" in err
    assert "warning" in err  # a warning, not a silent drop

    # The store-boundary strip is the guarantee: no credential persists.
    store = LedgerStore.open(str(tmp_path / "ledger.db"))
    try:
        turn = store.list_turns()[-1]
        cfg = turn.endpoint_config
        assert "api_key" not in cfg
        assert "authorization" not in cfg
        assert "sk-SECRET" not in json.dumps(cfg)
        # The allow-listed keys survive the strip.
        assert cfg["seed"] == 42
        assert cfg["temperature"] == 0.0
    finally:
        store.close()


def test_persist_trace_warns_on_credential_in_trace_endpoint(capsys) -> None:
    """persist_trace (capture) warns on a credential-shaped trace endpoint field.

    The other half of add-trace-endpoint-credential-preflight-warning: the
    capture trace-load path emits the same one-line stderr warning so a user
    who copy-pasted a working config block into a native-export sidecar
    ``<trace>.turn.json`` is told the credential is unused for replay (auth
    comes from ``LEDGERMEM_API_KEY``) and will be stripped from the ledger.
    """
    from ledgermem import capture

    trace = Trace(
        prompt="p",
        rows=[],
        endpoint={
            "base_url": "https://x.example/v1",
            "model": "m",
            "seed": 42,
            "temperature": 0.0,
            "api_key": "sk-SECRET",
            "authorization": "Bearer sk-OTHER",
        },
        turn_key=None,
    )
    store = LedgerStore.open(":memory:")
    try:
        turn_id = capture.persist_trace(trace, store)
        persisted = store.get_turn(turn_id).endpoint_config
    finally:
        store.close()

    err = capsys.readouterr().err
    assert "api_key" in err
    assert "authorization" in err
    assert "LEDGERMEM_API_KEY" in err
    # And the strip still guarantees no leak via the capture path too.
    assert "api_key" not in persisted
    assert "authorization" not in persisted
    assert set(persisted) == {"base_url", "model", "seed", "temperature"}


# ---------------------------------------------------------------------------
# v0.6.0 — fix-trace-load-errors-raw-traceback
# ---------------------------------------------------------------------------


def _write_trace(tmp_path: Path, lines: list[str]) -> Path:
    """Write a list of JSONL records to a trace file and return the path."""
    path = tmp_path / "trace.jsonl"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_read_trace_missing_file_raises_value_error(tmp_path: Path) -> None:
    """A missing trace file raises ValueError (surfaced as ClickException at the
    CLI), never a raw FileNotFoundError traceback — the trace CLI arg is
    click.Path(exists=False) so click does not guard the missing-file case."""
    with pytest.raises(ValueError) as exc:
        read_trace(tmp_path / "does-not-exist.jsonl")
    assert "not found" in str(exc.value)


def test_read_trace_row_missing_required_field_fails_fast(tmp_path: Path) -> None:
    """A hand-edited row missing source/role/content fails at LOAD with a
    line-numbered message, not as a late KeyError after the N+1 ablation."""
    bad = _write_trace(
        tmp_path,
        [
            json.dumps({"kind": "turn", "prompt": "p", "endpoint": {}}),
            # row 2 is missing 'source'
            json.dumps({"kind": "row", "role": "observation", "content": "c"}),
        ],
    )
    with pytest.raises(ValueError) as exc:
        read_trace(bad)
    msg = str(exc.value)
    assert "source" in msg
    assert ":2" in msg  # line-numbered, so the user can find the bad row


def test_read_trace_row_invalid_source_vocabulary_fails_fast(tmp_path: Path) -> None:
    """A row with a source not in MEMORY_SOURCES fails at load (the bulk-insert
    path bypassed the single-row vocabulary check before this guard)."""
    bad = _write_trace(
        tmp_path,
        [
            json.dumps({"kind": "turn", "prompt": "p", "endpoint": {}}),
            json.dumps(
                {
                    "kind": "row",
                    "source": "bogus-store",
                    "role": "observation",
                    "content": "c",
                }
            ),
        ],
    )
    with pytest.raises(ValueError) as exc:
        read_trace(bad)
    assert "bogus-store" in str(exc.value)


def test_run_replay_missing_trace_surfaces_as_clickexception(tmp_path: Path) -> None:
    """A missing trace file surfaces as a ClickException, never a raw traceback."""
    with pytest.raises(click.ClickException) as exc_info:
        ablation.run_replay(
            trace=str(tmp_path / "missing.jsonl"),
            ledger_path=str(tmp_path / "ledger.db"),
            baseline_samples=3,
            client_factory=lambda t, s, temp: StubClient(),
        )
    assert "not found" in str(exc_info.value.message)


def test_run_replay_malformed_trace_surfaces_as_clickexception(tmp_path: Path) -> None:
    """A malformed trace (no turn record) surfaces as a ClickException."""
    bad = _write_trace(
        tmp_path,
        [
            json.dumps(
                {
                    "kind": "row",
                    "source": "claude-mem",
                    "role": "observation",
                    "content": "c",
                }
            )
        ],
    )
    with pytest.raises(click.ClickException) as exc_info:
        ablation.run_replay(
            trace=str(bad),
            ledger_path=str(tmp_path / "ledger.db"),
            baseline_samples=3,
            client_factory=lambda t, s, temp: StubClient(),
        )
    assert "turn" in str(exc_info.value.message)


def test_run_replay_row_missing_field_fails_fast_before_endpoint_call(
    tmp_path: Path,
) -> None:
    """A row missing a required field fails at trace load, BEFORE any endpoint
    call — the client factory is never invoked, so the N+1 ablation never runs.

    Regression for fix-trace-load-errors-raw-traceback: read_trace copied each
    row verbatim with no field check, so a row missing source/role/content
    raised a raw KeyError in insert_memory_rows AFTER the full N+1 ablation had
    already run. read_trace now validates fields at load, failing fast.
    """
    bad = _write_trace(
        tmp_path,
        [
            json.dumps({"kind": "turn", "prompt": "p", "endpoint": {}}),
            # row 2 is missing 'content'
            json.dumps({"kind": "row", "source": "claude-mem", "role": "observation"}),
        ],
    )

    calls = {"n": 0}

    def factory(trace: Trace, seed: int, temperature: float) -> StubClient:
        calls["n"] += 1
        return StubClient()

    with pytest.raises(click.ClickException) as exc_info:
        ablation.run_replay(
            trace=str(bad),
            ledger_path=str(tmp_path / "ledger.db"),
            baseline_samples=3,
            client_factory=factory,
        )
    assert "content" in str(exc_info.value.message)
    # The client factory (and thus the N+1 ablation) was never reached.
    assert calls["n"] == 0


def test_run_capture_missing_trace_surfaces_as_clickexception(tmp_path: Path) -> None:
    """The capture path surfaces a missing trace as a ClickException too
    (load_trace -> read_trace raises ValueError -> run_capture guard)."""
    from ledgermem import capture

    with pytest.raises(click.ClickException) as exc_info:
        capture.run_capture(
            trace=str(tmp_path / "missing.jsonl"),
            ledger_path=str(tmp_path / "ledger.db"),
            source=None,
        )
    assert "not found" in str(exc_info.value.message)


# ---------------------------------------------------------------------------
# v0.6.0 — fix-token-logprob-silent-all-inert
# ---------------------------------------------------------------------------


class NoLogprobStubClient:
    """Replay stub whose completions carry NO logprobs (logprobs=[]).

    Regression for fix-token-logprob-silent-all-inert: an endpoint that accepts
    logprobs=True but returns logprobs:null / omits choices[0].logprobs.content
    (common for the non-OpenAI deployments LedgerMem targets — DeepSeek/Qwen/
    Kimi/GLM, vLLM/proxy configs) surfaces an empty carrier.
    token_logprob_distance([], []) returned 0.0 and classify_delta skipped the
    degenerate branch because the baseline was ALSO empty, so every ablated row
    read inert — a silent false-inert ledger claiming nothing mattered, with no
    warning. ablate_turn now raises when the baseline carrier is empty for
    token_logprob so run_replay surfaces a ClickException instead.
    """

    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def complete(
        self, messages: list[dict[str, str]], **overrides: object
    ) -> ChatResult:
        self.calls.append(dict(overrides))
        return ChatResult(
            text="To rate-limit /login:\nuse slowapi Limiter",
            prompt_tokens=0,
            completion_tokens=0,
            total_tokens=0,
            model="stub",
            finish_reason="stop",
            raw={},
            logprobs=[],  # the endpoint accepted logprobs=True but returned none
        )


def test_ablate_turn_token_logprob_raises_when_endpoint_returns_no_logprobs() -> None:
    """--kind token_logprob against an endpoint returning no logprobs raises,
    instead of silently labeling every row inert.

    Before the fix this produced a false-inert ledger (every row 'unchanged')
    with no warning; the operator was never told the endpoint returned no
    logprobs. The raise fires after the baseline samples — BEFORE the per-row
    N+1 ablation — so the expensive ablation does not run pointlessly.
    """
    trace = read_trace(FIXTURE)
    client = NoLogprobStubClient()
    with pytest.raises(ValueError) as exc_info:
        ablation.ablate_turn(trace, client, baseline_samples=3, kind="token_logprob")
    msg = str(exc_info.value).lower()
    assert "logprob" in msg
    assert "endpoint" in msg  # actionable: points at the endpoint, not a no-op 0.0
    # Only the 3 baseline samples ran; the 7-row N+1 ablation never started.
    assert len(client.calls) == 3


def test_run_replay_token_logprob_no_logprobs_surfaces_as_clickexception(
    tmp_path: Path,
) -> None:
    """run_replay surfaces the no-logprobs failure as a ClickException, never a
    raw traceback and never a silent all-inert ledger."""
    with pytest.raises(click.ClickException) as exc_info:
        ablation.run_replay(
            trace=str(FIXTURE),
            ledger_path=str(tmp_path / "ledger.db"),
            baseline_samples=3,
            kind="token_logprob",
            client_factory=lambda t, s, temp: NoLogprobStubClient(),
        )
    assert "logprob" in str(exc_info.value.message).lower()


# ---------------------------------------------------------------------------
# v0.6.0 — fix-confidence-band-degenerate-at-temp-zero
# ---------------------------------------------------------------------------


def test_confidence_band_varies_with_margin_at_temp_zero() -> None:
    """At temperature-0 / fixed-seed (spread == 0) confidence must vary with the
    delta margin, not collapse to a constant 1-exp(-1) ~= 0.632 for every
    changed row.

    Regression for fix-confidence-band-degenerate-at-temp-zero: the default
    config ships a deterministic baseline (spread == 0), and the old
    ``scale = max(margin, 1e-6)`` collapsed to ``margin`` for any margin > 1e-6,
    making margin/scale == 1 and confidence == 1-exp(-1) for EVERY changed row
    regardless of whether the delta cleared the floor by 0.03 or 0.9 — defeating
    the documented 'how far above the floor' intent. With an absolute scale of
    1.0, confidence = 1-exp(-margin) increases monotonically with margin.
    """
    # spread == 0 — the deterministic baseline the advertised temp-0 replay yields.
    floor = NoiseFloor(mean=0.0, spread=0.0, value=0.02, samples=3)
    small_margin = classify_delta("aaaa", "aaab", floor)  # ~0.23 margin
    large_margin = classify_delta("aaaa", "zzzz", floor)  # ~0.98 margin
    assert small_margin.verdict == "changed"
    assert large_margin.verdict == "changed"
    # The load-bearing assertion: confidence varies with margin. The old code
    # returned ~0.632 for BOTH, so this would have been equality.
    assert large_margin.confidence > small_margin.confidence
    # A small-margin row must read well below the degenerate 0.632 constant the
    # old code produced regardless of margin.
    const = 1 - math.exp(-1)
    assert small_margin.confidence < const - 0.1


# ---------------------------------------------------------------------------
# v0.7.0 — fix-replay-parse-malformed-response-traceback
# ---------------------------------------------------------------------------


def _malformed_response(kind: str) -> dict | None:
    """Build a 200 body that is valid JSON but malformed for ``_parse``.

    Mirrors the wire shape of non-OpenAI deployments LedgerMem targets
    (DeepSeek/Qwen/Kimi/GLM, vLLM/proxy configs): a 200 whose ``usage`` carries
    NULL field values (key present, value null), a ``null`` choice element, or a
    top-level ``null`` body.
    """
    choice = {"message": {"content": "hi"}, "finish_reason": "stop"}
    if kind == "null_usage":
        return {
            "choices": [choice],
            "usage": {
                "prompt_tokens": None,
                "completion_tokens": None,
                "total_tokens": None,
            },
        }
    if kind == "null_choice":
        return {"choices": [None], "usage": {}}
    if kind == "null_body":
        return None
    raise ValueError(f"unknown malformed-response kind: {kind}")


def test_parse_raises_replay_error_for_null_usage_tokens() -> None:
    """A 200 body whose ``usage`` has null token values (key present, value
    null — common for DeepSeek/Qwen/Kimi/GLM, vLLM/proxy configs) must raise a
    clean ReplayError, not escape as a raw ``int(None) -> TypeError``.

    Regression for fix-replay-parse-malformed-response-traceback: ``_parse``
    had no error boundary, so ``usage.get("prompt_tokens", 0)`` returned
    ``None`` (the key is present, so the default is NOT used) and ``int(None)``
    raised TypeError — which is NOT a subclass of ValueError, so
    ``run_replay``'s ``except (ReplayError, ValueError)`` let it escape as a raw
    traceback. ``_parse`` now wraps the field access so a malformed-but-JSON
    response raises ReplayError (caught by run_replay as a one-line
    ClickException).
    """
    from ledgermem.replay_client import ReplayClient

    with pytest.raises(ReplayError) as exc_info:
        ReplayClient._parse(_malformed_response("null_usage"))
    # A useful, parse-failure-naming message — not a raw TypeError traceback.
    assert "malformed" in str(exc_info.value).lower()


def test_parse_raises_replay_error_for_null_choice_element() -> None:
    """A 200 body whose ``choices`` is ``[null]`` (a null choice element) must
    raise a clean ReplayError, not escape as a raw
    ``None.get("message") -> AttributeError``.

    Regression for fix-replay-parse-malformed-response-traceback: ``_parse``
    had no error boundary, so ``choices[0]`` was ``None`` and
    ``choice.get("message")`` raised AttributeError — not a subclass of
    ValueError, so ``run_replay``'s ``except (ReplayError, ValueError)`` let it
    escape as a raw traceback.
    """
    from ledgermem.replay_client import ReplayClient

    with pytest.raises(ReplayError) as exc_info:
        ReplayClient._parse(_malformed_response("null_choice"))
    assert "malformed" in str(exc_info.value).lower()


def test_parse_raises_replay_error_for_null_body() -> None:
    """A 200 body that is itself ``null`` must raise a clean ReplayError, not
    escape as a raw ``None.get("choices") -> AttributeError``.

    Regression for fix-replay-parse-malformed-response-traceback: ``_parse``
    had no error boundary, so a top-level ``null`` body raised AttributeError on
    the very first ``data.get("choices")`` access — before the "no choices"
    guard — and escaped ``run_replay``'s ``except (ReplayError, ValueError)``
    as a raw traceback.
    """
    from ledgermem.replay_client import ReplayClient

    with pytest.raises(ReplayError) as exc_info:
        ReplayClient._parse(_malformed_response("null_body"))
    assert "malformed" in str(exc_info.value).lower()


class _MalformedResponseClient:
    """A replay client whose ``complete()`` runs the real ``_parse`` on a
    malformed-but-JSON response, so the end-to-end ``run_replay`` path proves
    the new ``_parse`` ReplayError is caught and surfaced as a ClickException
    (not a raw traceback), with the ``finally`` client close preserved.

    Mirrors the v0.4.0 ``_ReplayErrorClient`` pattern, but instead of raising
    ReplayError directly it exercises the real ``ReplayClient._parse`` boundary
    on a malformed response — the exact production tail ``complete()`` ends
    with (``return self._parse(data)``).
    """

    def __init__(self, response: dict | None) -> None:
        self._response = response
        self.closed = False

    def complete(
        self, messages: list[dict[str, str]], **overrides: object
    ) -> ChatResult:
        from ledgermem.replay_client import ReplayClient

        return ReplayClient._parse(self._response)

    def close(self) -> None:
        self.closed = True


def test_run_replay_surfaces_malformed_response_as_clickexception(
    tmp_path: Path,
) -> None:
    """A malformed-but-JSON replay response surfaces as a clean ClickException
    via the ``_parse`` boundary, never a raw TypeError/AttributeError traceback,
    and the ``finally`` block still closes the client.

    Regression for fix-replay-parse-malformed-response-traceback: before the
    fix, ``_parse`` raised raw TypeError/AttributeError on a malformed
    response, which are NOT subclasses of ValueError and so escaped
    ``run_replay``'s ``except (ReplayError, ValueError)`` as an uncaught
    traceback — the same broken-error-path class the v0.4.0
    fix-replay-error-uncaught-traceback closed (but only for ReplayError).
    With the ``_parse`` error boundary the malformed response raises
    ReplayError, which ``run_replay`` catches and re-raises as a one-line
    ClickException.
    """
    client = _MalformedResponseClient(_malformed_response("null_usage"))
    with pytest.raises(click.ClickException) as exc_info:
        ablation.run_replay(
            trace=str(FIXTURE),
            ledger_path=str(tmp_path / "ledger.db"),
            baseline_samples=3,
            client_factory=lambda t, s, temp: client,
        )
    # A one-line parse-failure message, not a Python traceback. The raw
    # TypeError/AttributeError must NOT escape to the CLI.
    assert "malformed" in str(exc_info.value.message).lower()
    # The finally block still closed the client (no resource leak on failure).
    assert client.closed is True



# ---------------------------------------------------------------------------
# v0.9.0 — fix-prune-nonexistent-turn-false-report
# ---------------------------------------------------------------------------


def test_run_prune_nonexistent_turn_errors_instead_of_false_report(
    tmp_path: Path,
) -> None:
    """prune --turn <unknown id> errors; it never claims unproven causality.

    Regression for fix-prune-nonexistent-turn-false-report: an unknown turn id
    made inert_rows return [] and the report claim "every retrieved row moved
    the output" (exit 0) for a turn that does not exist.
    """
    ledger_path = str(tmp_path / "ledger.db")
    ablation.run_replay(
        trace=str(FIXTURE),
        ledger_path=ledger_path,
        baseline_samples=3,
        client_factory=lambda t, s, temp: StubClient(),
    )
    with pytest.raises(click.ClickException, match="no turn #999 found"):
        ablation.run_prune(ledger_path=ledger_path, turn_id=999, dry_run=True)


def test_run_prune_not_replayed_turn_reports_honestly(tmp_path: Path) -> None:
    """A captured-but-never-replayed turn reads "not replayed yet", not inert.

    Regression for fix-prune-nonexistent-turn-false-report: a turn with zero
    influence records made the old report claim every row moved the output —
    unmeasured, not proven.
    """
    from ledgermem import capture as capture_module

    ledger_path = str(tmp_path / "ledger.db")
    # Capture the sample turn WITHOUT any ablation: the turn exists, its rows
    # are unmeasured.
    capture_module.run_capture(trace=str(FIXTURE), ledger_path=ledger_path, source=None)

    result = ablation.run_prune(ledger_path=ledger_path, dry_run=True)
    assert result == []


def test_run_prune_replayed_no_inert_still_reports(tmp_path: Path) -> None:
    """A replayed turn keeps the classic no-inert report (behavior unchanged)."""
    ledger_path = str(tmp_path / "ledger.db")
    ablation.run_replay(
        trace=str(FIXTURE),
        ledger_path=ledger_path,
        baseline_samples=3,
        client_factory=lambda t, s, temp: StubClient(),
    )
    inert = ablation.run_prune(ledger_path=ledger_path, dry_run=True)
    assert isinstance(inert, list)


# ---------------------------------------------------------------------------
# v0.10.0 — fix-trace-field-type-raw-traceback
# ---------------------------------------------------------------------------


def _trace_with_bad_prompt(tmp_path: Path) -> Path:
    path = tmp_path / "bad.jsonl"
    path.write_text(
        json.dumps({"kind": "turn", "prompt": {"nested": "object"}})
        + "\n"
        + json.dumps(
            {"kind": "row", "source": "claude-mem", "role": "observation", "content": "c"}
        )
        + "\n",
        encoding="utf-8",
    )
    return path


def test_run_replay_non_string_turn_field_is_clickexception(tmp_path: Path) -> None:
    """A dict prompt surfaces as a ClickException before any endpoint call.

    Regression for fix-trace-field-type-raw-traceback: the same trace used to
    reach the SQLite binder after the full N+1 ablation and escape as a raw
    ``sqlite3.ProgrammingError``/``IntegrityError`` traceback.
    """
    calls = {"n": 0}

    def factory(trace: Trace, seed: int, temperature: float) -> StubClient:
        calls["n"] += 1
        return StubClient()

    with pytest.raises(click.ClickException, match="'prompt' must be a string"):
        ablation.run_replay(
            trace=str(_trace_with_bad_prompt(tmp_path)),
            ledger_path=str(tmp_path / "ledger.db"),
            baseline_samples=3,
            client_factory=factory,
        )
    assert calls["n"] == 0


def test_run_capture_non_string_turn_field_is_clickexception(tmp_path: Path) -> None:
    """The capture path surfaces the same ValueError as a one-line error."""
    from ledgermem import capture

    with pytest.raises(click.ClickException, match="'prompt' must be a string"):
        capture.run_capture(
            trace=str(_trace_with_bad_prompt(tmp_path)),
            ledger_path=str(tmp_path / "ledger.db"),
            source=None,
        )


# ---------------------------------------------------------------------------
# v0.10.0 — fix-replay-native-export-source
# ---------------------------------------------------------------------------


def _native_export_with_sidecar(tmp_path: Path) -> Path:
    """Copy the shipped claude-mem export and add its turn-descriptor sidecar."""
    export = tmp_path / "export.json"
    export.write_bytes(
        (Path(__file__).parent / "fixtures" / "sample_claude_mem_export.json").read_bytes()
    )
    Path(f"{export}.turn.json").write_text(
        json.dumps(
            {
                "prompt": "In api/server.py, add a rate limiter to the /login endpoint.",
                "endpoint": {
                    "base_url": "https://api.openai.com/v1",
                    "model": "gpt-4o-mini",
                    "seed": 42,
                    "temperature": 0.0,
                },
            }
        ),
        encoding="utf-8",
    )
    return export


def test_run_replay_accepts_native_export_with_source(tmp_path: Path) -> None:
    """`replay --source claude-mem` replays a native export via capture's loader.

    Regression for fix-replay-native-export-source: replay only read LedgerMem
    trace JSONL, so the `next: ledgermem replay <export>` command that capture
    printed for a native export always failed with "invalid JSON".
    """
    export = _native_export_with_sidecar(tmp_path)
    ledger_path = str(tmp_path / "ledger.db")

    turn_id = ablation.run_replay(
        trace=str(export),
        source="claude-mem",
        ledger_path=ledger_path,
        baseline_samples=3,
        client_factory=lambda t, s, temp: StubClient(),
    )

    store = LedgerStore.open(ledger_path)
    try:
        turn = store.get_turn(turn_id)
        # The sidecar's prompt + endpoint drove the replay and were persisted.
        assert turn.prompt.startswith("In api/server.py")
        assert turn.endpoint_config["model"] == "gpt-4o-mini"
        # All four normalized rows (2 observations + summary + prompt) ablated.
        assert len(store.get_memory_rows(turn_id)) == 4
        assert len(store.get_influence(turn_id)) == 4
    finally:
        store.close()


def test_run_replay_warns_on_empty_prompt(tmp_path: Path, capsys) -> None:
    """A native export without its sidecar still replays, but warns.

    The ablation would otherwise print an authoritative-looking shock number
    for a baseline that answered an empty question.
    """
    export = tmp_path / "export.json"
    export.write_bytes(
        (Path(__file__).parent / "fixtures" / "sample_claude_mem_export.json").read_bytes()
    )
    ablation.run_replay(
        trace=str(export),
        source="claude-mem",
        ledger_path=str(tmp_path / "ledger.db"),
        baseline_samples=3,
        client_factory=lambda t, s, temp: StubClient(),
    )
    assert "empty prompt" in capsys.readouterr().err


def test_replay_cli_threads_source(monkeypatch, tmp_path: Path) -> None:
    """The replay CLI forwards --source to run_replay (default stays None)."""
    from click.testing import CliRunner

    from ledgermem import cli

    captured: dict = {}

    def fake_run_replay(**kwargs: object) -> int:
        captured.update(kwargs)
        return 1

    monkeypatch.setattr(ablation, "run_replay", fake_run_replay)
    result = CliRunner().invoke(
        cli.cli,
        [
            "replay",
            "export.json",
            "--source",
            "claude-mem",
            "--ledger",
            str(tmp_path / "x.db"),
        ],
    )
    assert result.exit_code == 0, result.output
    assert captured["source"] == "claude-mem"


# ---------------------------------------------------------------------------
# v0.11.0 — fix-unmeasurable-baseline-all-inert
# ---------------------------------------------------------------------------


def test_saturated_noise_floor_reads_degenerate_not_inert() -> None:
    """A floor at the metric's 1.0 maximum certifies nothing — so it certifies nothing.

    Regression for fix-unmeasurable-baseline-all-inert: noise_floor returns
    ``mean + sigma*spread`` unbounded while every delta metric is normalized to
    0..1, so a floor >= 1.0 can never be cleared and every row read
    ``unchanged`` — a confident all-inert ledger for an unmeasurable turn.
    """
    floor = noise_floor(["aaaa", "bbbb", "cccc"])
    assert floor.value >= 1.0
    result = classify_delta("aaaa", "bbbb", floor)
    assert result.verdict == "degenerate"
    assert result.delta_score == pytest.approx(1.0)
    assert result.confidence == 0.0
    assert multi_sample_verdict("aaaa", ["bbbb", "cccc"], floor).verdict == "degenerate"


class DriftingClient:
    """An unstable endpoint: two very different replies, alternating.

    The baseline replays therefore disagree by the whole metric range, which is
    how ``mean + sigma*spread`` overshoots 1.0 on a real temperature>0 endpoint.
    """

    def __init__(self) -> None:
        self.calls = 0

    def complete(self, messages: list[dict[str, str]], **overrides: object) -> ChatResult:
        self.calls += 1
        text = "0123456789" if self.calls % 2 else "abcdefghij"
        return ChatResult(
            text=text,
            prompt_tokens=0,
            completion_tokens=0,
            total_tokens=0,
            model="stub",
            finish_reason="stop",
            raw={},
        )


def test_ablate_turn_with_jittery_baseline_claims_no_inert_rows() -> None:
    """An unmeasurable baseline must not yield a single ``unchanged`` row."""
    trace = read_trace(FIXTURE)
    _, floor, results = ablation.ablate_turn(
        trace, DriftingClient(), baseline_samples=3
    )
    assert floor.value >= 1.0
    counts = ablation.summarize(results)
    assert counts["unchanged"] == 0
    assert counts["degenerate"] == len(results)


def test_empty_baseline_reads_degenerate_not_inert() -> None:
    """A blank baseline (reasoning-only endpoint) is unresolved, never inert.

    Before the fix the degenerate branch required a NON-degenerate baseline, so
    an identical blank ablated reply scored 0.0 and every row read inert.
    """
    floor = NoiseFloor(mean=0.0, spread=0.0, value=0.02, samples=3)
    assert classify_delta("", "", floor).verdict == "degenerate"
    assert classify_delta("", "a real answer", floor).verdict == "degenerate"
    assert classify_delta("   ", "   ", floor).verdict == "degenerate"
    # A measurable baseline keeps its existing verdicts.
    assert classify_delta("answer", "answer", floor).verdict == "unchanged"
    assert classify_delta("answer", "something else", floor).verdict == "changed"


# ---------------------------------------------------------------------------
# v0.11.0 — fix-zero-row-replay-vacuous-shock
# ---------------------------------------------------------------------------


def test_shock_line_zero_rows_is_not_a_vacuous_all_clear() -> None:
    """"0 of 0 ... never mattered" claims a result for a turn never measured."""
    line = ablation.shock_line([])
    assert "never mattered" not in line
    assert "nothing to report" in line


def test_run_replay_zero_rows_does_not_print_vacuous_shock(
    tmp_path: Path, capsys
) -> None:
    """Replaying a turn with no retrieved rows reports honestly, at the source."""
    trace_file = tmp_path / "zero.jsonl"
    trace_file.write_text(
        json.dumps(
            {
                "kind": "turn",
                "prompt": "why did the build fail?",
                "endpoint": {},
                "turn_key": "zero-row",
                "baseline_output": "",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    turn_id = ablation.run_replay(
        trace=str(trace_file),
        ledger_path=str(tmp_path / "zero.db"),
        client_factory=lambda t, s, temp: StubClient(),
    )
    out = capsys.readouterr().out
    assert "0 of 0" not in out
    assert "nothing to report" in out

    store = LedgerStore.open(str(tmp_path / "zero.db"))
    try:
        assert store.get_turn(turn_id) is not None
        assert store.get_memory_rows(turn_id) == []
    finally:
        store.close()
