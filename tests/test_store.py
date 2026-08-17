"""Tests for the SQLite ledger store (insert / query / get_ledger / inert_rows)."""

from __future__ import annotations

import json

import pytest

from ledgermem.store import DELTA_KINDS, ENDPOINT_CONFIG_KEYS, LedgerStore


@pytest.fixture()
def store() -> LedgerStore:
    s = LedgerStore.open(":memory:")
    yield s
    s.close()


def _seed_turn(store: LedgerStore) -> tuple[int, list[int]]:
    """Insert one turn with three memory rows; return (turn_id, row_ids)."""
    turn_id = store.insert_turn(
        prompt="add a rate limiter to /login",
        endpoint_config={"model": "gpt-4o-mini", "seed": 42, "temperature": 0.0},
        turn_key="turn-1",
    )
    row_ids = store.insert_memory_rows(
        turn_id,
        [
            {
                "source": "claude-mem",
                "role": "observation",
                "content": "use slowapi Limiter",
                "external_id": "obs-1",
                "raw_json": {"id": 1},
            },
            {
                "source": "claude-mem",
                "role": "summary",
                "content": "Request: rate limit\nLearned: use @limiter.limit",
                "external_id": "sum-2",
            },
            {
                "source": "mem0",
                "role": "observation",
                "content": "unrelated: tailwind teal palette",
                "external_id": "mem-3",
            },
        ],
    )
    return turn_id, row_ids


def test_insert_and_get_turn(store: LedgerStore) -> None:
    turn_id, _ = _seed_turn(store)
    turn = store.get_turn(turn_id)
    assert turn is not None
    assert turn.prompt == "add a rate limiter to /login"
    assert turn.turn_key == "turn-1"
    # endpoint_config round-trips through JSON as a dict.
    assert turn.endpoint_config["model"] == "gpt-4o-mini"
    assert turn.endpoint_config["seed"] == 42


def test_set_turn_output(store: LedgerStore) -> None:
    turn_id, _ = _seed_turn(store)
    store.set_turn_output(turn_id, "here is the rate-limited handler")
    assert store.get_turn(turn_id).output == "here is the rate-limited handler"


def test_memory_rows_round_trip(store: LedgerStore) -> None:
    turn_id, row_ids = _seed_turn(store)
    rows = store.get_memory_rows(turn_id)
    assert len(rows) == 3
    assert [r.id for r in rows] == row_ids
    assert rows[0].source == "claude-mem"
    assert rows[0].role == "observation"
    assert rows[0].external_id == "obs-1"
    assert rows[0].raw_json == {"id": 1}
    # A row without raw_json defaults to {}.
    assert rows[1].raw_json == {}


def test_insert_memory_row_rejects_bad_source(store: LedgerStore) -> None:
    turn_id = store.insert_turn(prompt="p")
    with pytest.raises(ValueError):
        store.insert_memory_row(
            turn_id=turn_id, source="not-a-store", role="observation", content="x"
        )


def test_insert_memory_row_rejects_bad_role(store: LedgerStore) -> None:
    turn_id = store.insert_turn(prompt="p")
    with pytest.raises(ValueError):
        store.insert_memory_row(
            turn_id=turn_id, source="mem0", role="bogus", content="x"
        )


def test_influence_upsert_and_get(store: LedgerStore) -> None:
    turn_id, row_ids = _seed_turn(store)
    store.insert_influence(
        turn_id=turn_id,
        memory_row_id=row_ids[0],
        delta_kind="edit_distance",
        delta_score=0.42,
        confidence=0.8,
        verdict="changed",
        ablated_output="different output",
    )
    # A second insert on the same (turn, row) upserts rather than duplicating.
    store.insert_influence(
        turn_id=turn_id,
        memory_row_id=row_ids[0],
        delta_kind="edit_distance",
        delta_score=0.55,
        confidence=0.9,
        verdict="changed",
        ablated_output="yet another output",
    )
    influence = store.get_influence(turn_id)
    assert len(influence) == 1
    assert influence[0].delta_score == pytest.approx(0.55)
    assert influence[0].ablated_output == "yet another output"


def test_influence_rejects_bad_verdict(store: LedgerStore) -> None:
    turn_id, row_ids = _seed_turn(store)
    with pytest.raises(ValueError):
        store.insert_influence(
            turn_id=turn_id,
            memory_row_id=row_ids[0],
            delta_kind="edit_distance",
            delta_score=0.1,
            confidence=0.0,
            verdict="maybe",
        )


def test_get_ledger_joins_rows_and_influence(store: LedgerStore) -> None:
    turn_id, row_ids = _seed_turn(store)
    # Row 0 changed (high delta), row 2 unchanged (inert); row 1 has no influence.
    store.insert_influence(
        turn_id=turn_id, memory_row_id=row_ids[0], delta_kind="edit_distance",
        delta_score=0.6, confidence=0.9, verdict="changed", ablated_output="X",
    )
    store.insert_influence(
        turn_id=turn_id, memory_row_id=row_ids[2], delta_kind="edit_distance",
        delta_score=0.0, confidence=0.0, verdict="unchanged", ablated_output="",
    )
    ledger = store.get_ledger(turn_id)
    assert len(ledger) == 3
    # Sorted: computed influence first (highest delta), rows without influence last.
    assert ledger[0]["row_id"] == row_ids[0]
    assert ledger[0]["verdict"] == "changed"
    assert ledger[-1]["verdict"] is None  # row 1 (no influence yet)


def test_inert_rows_only_returns_unchanged(store: LedgerStore) -> None:
    turn_id, row_ids = _seed_turn(store)
    store.insert_influence(
        turn_id=turn_id, memory_row_id=row_ids[0], delta_kind="edit_distance",
        delta_score=0.6, confidence=0.9, verdict="changed",
    )
    store.insert_influence(
        turn_id=turn_id, memory_row_id=row_ids[1], delta_kind="edit_distance",
        delta_score=0.0, confidence=0.0, verdict="unchanged",
    )
    store.insert_influence(
        turn_id=turn_id, memory_row_id=row_ids[2], delta_kind="edit_distance",
        delta_score=1.0, confidence=0.0, verdict="degenerate",
    )
    inert = store.inert_rows(turn_id)
    # Only the 'unchanged' row is inert; 'degenerate' is unresolved, not inert.
    assert [r.id for r in inert] == [row_ids[1]]


def test_cascade_delete(store: LedgerStore) -> None:
    turn_id, row_ids = _seed_turn(store)
    store.insert_influence(
        turn_id=turn_id, memory_row_id=row_ids[0], delta_kind="edit_distance",
        delta_score=0.6, confidence=0.9, verdict="changed",
    )
    store._conn.execute("DELETE FROM turn WHERE id = ?", (turn_id,))
    store._conn.commit()
    assert store.get_memory_rows(turn_id) == []
    assert store.get_influence(turn_id) == []


def test_influence_accepts_every_advertised_delta_kind(store: LedgerStore) -> None:
    """The store must accept every kind metrics can select (vocabulary aligned)."""
    turn_id = store.insert_turn(prompt="p")
    row_ids = store.insert_memory_rows(
        turn_id,
        [
            {"source": "claude-mem", "role": "observation", "content": c}
            for c in ("a", "b", "c", "d")
        ],
    )
    assert len(row_ids) == 4
    for kind, rid in zip(DELTA_KINDS, row_ids):
        store.insert_influence(
            turn_id=turn_id,
            memory_row_id=rid,
            delta_kind=kind,
            delta_score=0.1,
            confidence=0.0,
            verdict="unchanged",
            ablated_output="",
        )
    assert {i.delta_kind for i in store.get_influence(turn_id)} == set(DELTA_KINDS)


# ---------------------------------------------------------------------------
# v0.3.0 — fix-replay-turn-key-unique-crash
# ---------------------------------------------------------------------------


def test_insert_turn_replaces_on_turn_key_collision(store: LedgerStore) -> None:
    """Re-inserting the same keyed turn replaces (cascade) instead of crashing.

    Regression for the turn_key UNIQUE crash: ``turn.turn_key TEXT UNIQUE``
    but ``insert_turn`` used a plain INSERT with no ON CONFLICT, so
    capture->replay (or replay x2) on a keyed trace raised
    ``sqlite3.IntegrityError: UNIQUE constraint failed: turn.turn_key``.
    ``INSERT OR REPLACE`` turns the collision into a replace (cascade-dropping
    the old turn's rows + influence) so re-running replay on a keyed trace is
    idempotent, not a crash. The UNIQUE constraint is kept.
    """
    turn_id_a = store.insert_turn(prompt="add a rate limiter", turn_key="turn-1")
    store.insert_memory_rows(
        turn_id_a,
        [{"source": "claude-mem", "role": "observation", "content": "row A"}],
    )

    # Re-inserting the SAME keyed turn must NOT raise IntegrityError.
    turn_id_b = store.insert_turn(prompt="add a rate limiter (replay)", turn_key="turn-1")
    store.insert_memory_rows(
        turn_id_b,
        [{"source": "claude-mem", "role": "observation", "content": "row B"}],
    )

    # The old turn's memory rows cascade-dropped with the replaced turn.
    assert store.get_memory_rows(turn_id_a) == []
    # The new turn has exactly its own rows (old ones not stacked on top).
    rows_b = store.get_memory_rows(turn_id_b)
    assert len(rows_b) == 1
    assert rows_b[0].content == "row B"
    # Exactly one turn row exists for the key (the UNIQUE constraint still holds).
    keyed = [t for t in store.list_turns() if t.turn_key == "turn-1"]
    assert len(keyed) == 1
    assert keyed[0].id == turn_id_b
    assert keyed[0].prompt == "add a rate limiter (replay)"


def test_insert_turn_distinct_when_turn_key_is_null(store: LedgerStore) -> None:
    """Un-keyed turns (turn_key=NULL) never collide: NULLs are distinct in SQL.

    Guards the INSERT OR REPLACE behavior so un-keyed turns still insert as
    distinct rows (the iterate loop and capture both insert un-keyed turns).
    """
    a = store.insert_turn(prompt="first un-keyed turn")
    b = store.insert_turn(prompt="second un-keyed turn")
    assert a != b
    turns = store.list_turns()
    assert len(turns) == 2


# ---------------------------------------------------------------------------
# v0.5.0 — fix-ledger-persists-trace-api-key
# ---------------------------------------------------------------------------


def test_insert_turn_strips_credentials_from_endpoint_config(store: LedgerStore) -> None:
    """insert_turn is the chokepoint that strips credentials from endpoint_config.

    Regression for fix-ledger-persists-trace-api-key: ``run_replay`` built the
    persisted endpoint as ``dict(parsed.endpoint or {})`` and only updated
    seed/temp/base_url/model (never removing ``api_key``), and
    ``capture.persist_trace`` passed ``trace.endpoint`` through unfiltered — so
    a trace whose endpoint block carried a copy-pasted ``api_key`` leaked
    verbatim into the SQLite ``turn.endpoint_config`` column, violating the
    ``to_endpoint_dict`` "never stores the credential" invariant. ``insert_turn``
    now filters to the allow-listed key set (base_url/model/seed/temperature)
    before ``json.dumps``, so no caller (current or future) can persist a
    credential.
    """
    secret_cfg = {
        "base_url": "https://x.example/v1",
        "model": "gpt-4o-mini",
        "seed": 42,
        "temperature": 0.0,
        "api_key": "sk-SECRET",
        "authorization": "Bearer sk-OTHER",
        "extra_field": "should-not-survive",
    }
    turn_id = store.insert_turn(prompt="p", endpoint_config=secret_cfg)
    persisted = store.get_turn(turn_id).endpoint_config

    # No credential-shaped field (and no stray field) survives.
    assert "api_key" not in persisted
    assert "authorization" not in persisted
    assert "extra_field" not in persisted
    assert "sk-SECRET" not in json.dumps(persisted)
    assert "sk-OTHER" not in json.dumps(persisted)
    # The allow-listed to_endpoint_dict key set survives intact.
    assert persisted["base_url"] == "https://x.example/v1"
    assert persisted["model"] == "gpt-4o-mini"
    assert persisted["seed"] == 42
    assert persisted["temperature"] == 0.0
    # Whitelist (not just a key-pop): exactly the allow-listed keys persist.
    assert set(persisted) == set(ENDPOINT_CONFIG_KEYS)


def test_insert_turn_handles_none_and_empty_endpoint_config(store: LedgerStore) -> None:
    """None / empty endpoint_config round-trip to {} after the sanitize chokepoint.

    Guards the v0.5.0 sanitize helper against a regression that would break the
    default (no-config) capture/replay path: ``_sanitize_endpoint_config(None)``
    and ``_sanitize_endpoint_config({})`` must both yield ``{}``, so un-keyed
    turns and turns with no endpoint block still persist cleanly.
    """
    a = store.insert_turn(prompt="none cfg", endpoint_config=None)
    b = store.insert_turn(prompt="empty cfg", endpoint_config={})
    assert store.get_turn(a).endpoint_config == {}
    assert store.get_turn(b).endpoint_config == {}
