"""Tests for metrics classification + the leave-one-out ablation engine.

Everything here runs OFFLINE: the replay client is a deterministic stub that
maps a message set to canned output text, so no network / API key is needed.
The stub is built so that removing a *relevant* memory row changes the output
(``changed``) while removing *dead-weight* rows leaves it identical
(``unchanged``) — which is exactly the shock-number logic under test.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from ledgermem import ablation
from ledgermem.adapters.jsonl import Trace, read_trace
from ledgermem.metrics import (
    NoiseFloor,
    classify_delta,
    multi_sample_verdict,
    noise_floor,
)
from ledgermem.replay_client import ChatResult
from ledgermem.store import LedgerStore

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
