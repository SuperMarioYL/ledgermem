"""SQLite ledger — persistence for turns, memory rows, and influence deltas.

The ledger is a single on-disk SQLite file (stdlib ``sqlite3`` only, no ORM,
no third-party dependency). It stores three tables that mirror the core
primitive in the MVP plan:

    turn         one captured agent turn: prompt, baseline output, and the
                 endpoint/replay config used to reproduce it.
    memory_row   one normalized retrieved memory row that was injected into the
                 prompt for a turn, tagged with the store it came from
                 (``claude-mem`` / ``mem0``) and its native id + role.
    influence    one leave-one-out ablation result: what happened to the output
                 when this row was held out (delta score, delta kind,
                 confidence, and the ablated output text).

Design notes
------------
* Foreign keys cascade: deleting a ``turn`` drops its rows and influence.
* Timestamps are stored as ISO-8601 UTC strings (``created_at``) so the ledger
  is human-readable when opened with any SQLite browser.
* ``endpoint_config`` and ``raw_json`` are stored as JSON text; helpers encode
  and decode transparently so callers pass/receive Python dicts.
* Every write helper returns the new row's integer primary key.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator

# ---------------------------------------------------------------------------
# Controlled vocabularies (kept in one place so callers and tests agree)
# ---------------------------------------------------------------------------

#: Memory stores LedgerMem can normalize rows from (see ``adapters/``).
MEMORY_SOURCES = ("claude-mem", "mem0")

#: The role a normalized memory row plays in the injected prompt.
MEMORY_ROLES = ("observation", "summary", "prompt")

#: How a per-row output delta was measured (see :mod:`ledgermem.metrics`).
#: Every advertised kind is implemented in ``metrics.DELTA_METRICS`` so a
#: ``delta_kind`` the store accepts can actually be computed. ``token_logprob``
#: is implemented too, but needs logprobs in the replay response: when the
#: endpoint returns none, the ablation refuses the run with a clear message
#: instead of certifying rows inert.
DELTA_KINDS = ("token_logprob", "edit_distance", "tool_call_diff", "token_set_jaccard")

#: The thresholded verdict for a single ablated row.
DELTA_VERDICTS = ("changed", "unchanged", "degenerate")

#: The endpoint_config keys a persisted turn may carry — mirrors the
#: :meth:`ledgermem.replay_client.ReplayConfig.to_endpoint_dict` key set
#: (base_url / model / seed / temperature) so the ledger records *how* a turn
#: was replayed without ever storing a credential. Any other key (e.g. an
#: accidentally copy-pasted ``api_key`` / ``authorization``) is dropped at the
#: :meth:`LedgerStore.insert_turn` chokepoint — the single boundary every
#: persisted turn passes through — so no caller can leak a plaintext secret
#: into the on-disk ledger.
ENDPOINT_CONFIG_KEYS = ("base_url", "model", "seed", "temperature")


_SCHEMA = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS turn (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    turn_key        TEXT    UNIQUE,               -- optional stable external key
    prompt          TEXT    NOT NULL,             -- rendered prompt template (sans rows)
    output          TEXT    NOT NULL DEFAULT '',  -- baseline assistant output
    endpoint_config TEXT    NOT NULL DEFAULT '{}',-- JSON: base_url / model / seed / temp
    created_at      TEXT    NOT NULL
);

CREATE TABLE IF NOT EXISTS memory_row (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    turn_id      INTEGER NOT NULL REFERENCES turn(id) ON DELETE CASCADE,
    source       TEXT    NOT NULL,   -- one of MEMORY_SOURCES
    external_id  TEXT,               -- native id in the source store (for prune)
    role         TEXT    NOT NULL,   -- one of MEMORY_ROLES
    content      TEXT    NOT NULL,   -- text as injected into the prompt
    raw_json     TEXT    NOT NULL DEFAULT '{}',  -- verbatim source row
    created_at   TEXT    NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_memory_row_turn ON memory_row(turn_id);

CREATE TABLE IF NOT EXISTS influence (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    turn_id        INTEGER NOT NULL REFERENCES turn(id) ON DELETE CASCADE,
    memory_row_id  INTEGER NOT NULL REFERENCES memory_row(id) ON DELETE CASCADE,
    delta_kind     TEXT    NOT NULL,   -- one of DELTA_KINDS
    delta_score    REAL    NOT NULL,   -- normalized 0..1 output distance
    confidence     REAL    NOT NULL,   -- 0..1 band (distance above noise floor)
    verdict        TEXT    NOT NULL,   -- one of DELTA_VERDICTS
    ablated_output TEXT    NOT NULL DEFAULT '',
    created_at     TEXT    NOT NULL,
    UNIQUE(turn_id, memory_row_id)
);

CREATE INDEX IF NOT EXISTS idx_influence_turn ON influence(turn_id);
"""


def _now() -> str:
    """Return the current UTC time as an ISO-8601 string."""
    return datetime.now(timezone.utc).isoformat()


def _sanitize_endpoint_config(
    endpoint_config: dict[str, Any] | None,
) -> dict[str, Any]:
    """Filter *endpoint_config* down to the allow-listed, credential-free keys.

    The on-disk ledger must never persist a credential
    (:meth:`ledgermem.replay_client.ReplayConfig.to_endpoint_dict` excludes the
    API key by contract); filtering to :data:`ENDPOINT_CONFIG_KEYS` at this
    single chokepoint covers every caller (``capture.persist_trace`` and
    ``ablation.run_replay`` alike), so a trace whose ``endpoint`` block carries
    a slip ``api_key`` / ``authorization`` is sanitized before ``json.dumps``
    rather than leaked into the SQLite ``turn.endpoint_config`` column.
    """
    if not endpoint_config:
        return {}
    return {
        key: endpoint_config[key]
        for key in ENDPOINT_CONFIG_KEYS
        if key in endpoint_config
    }


# ---------------------------------------------------------------------------
# Row dataclasses (returned by the query helpers)
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class TurnRecord:
    id: int
    turn_key: str | None
    prompt: str
    output: str
    endpoint_config: dict[str, Any]
    created_at: str


@dataclass(slots=True)
class MemoryRowRecord:
    id: int
    turn_id: int
    source: str
    external_id: str | None
    role: str
    content: str
    raw_json: dict[str, Any]
    created_at: str


@dataclass(slots=True)
class InfluenceRecord:
    id: int
    turn_id: int
    memory_row_id: int
    delta_kind: str
    delta_score: float
    confidence: float
    verdict: str
    ablated_output: str
    created_at: str


# ---------------------------------------------------------------------------
# Store
# ---------------------------------------------------------------------------


class LedgerStore:
    """Thin, explicit wrapper around a SQLite ledger file.

    Open a store and initialise the schema in one step::

        store = LedgerStore.open("run.ledger.db")
        turn_id = store.insert_turn(prompt="...", endpoint_config={...})

    Pass ``":memory:"`` as the path for an ephemeral in-memory ledger (used by
    the test-suite). The connection uses ``row_factory = sqlite3.Row`` so raw
    cursor rows are mapping-accessible, but the public helpers hand back typed
    dataclasses.
    """

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")

    # -- lifecycle ----------------------------------------------------------

    @classmethod
    def open(cls, path: str | Path = ":memory:") -> "LedgerStore":
        """Open (or create) a ledger at *path* and ensure the schema exists."""
        if path != ":memory:":
            path = Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(str(path))
        else:
            conn = sqlite3.connect(":memory:")
        store = cls(conn)
        store.init_schema()
        return store

    def init_schema(self) -> None:
        """Create tables + indexes if they do not already exist (idempotent)."""
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "LedgerStore":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Group several writes into one atomic transaction."""
        try:
            yield self._conn
        except Exception:
            self._conn.rollback()
            raise
        else:
            self._conn.commit()

    # -- inserts ------------------------------------------------------------

    def insert_turn(
        self,
        *,
        prompt: str,
        output: str = "",
        endpoint_config: dict[str, Any] | None = None,
        turn_key: str | None = None,
        created_at: str | None = None,
    ) -> int:
        """Insert a captured turn; return its integer id.

        Idempotent on ``turn_key``: a turn's ``turn_key`` is ``TEXT UNIQUE``
        (``_SCHEMA``), so re-inserting the SAME keyed turn — the documented
        ``capture``→``replay`` flow, or re-running ``replay`` to iterate
        against the same ledger — would raise ``sqlite3.IntegrityError``.
        ``INSERT OR REPLACE`` turns that collision into a *replace*: the old
        turn row is deleted (``memory_row`` + ``influence`` cascade-drop with
        it) and a fresh turn is inserted, so re-running ``replay`` on a keyed
        trace is idempotent rather than a crash. ``turn_key = NULL`` (no key)
        never collides (SQL NULLs are distinct), so un-keyed turns still
        insert as distinct rows.
        """
        cur = self._conn.execute(
            """
            INSERT OR REPLACE INTO turn (turn_key, prompt, output, endpoint_config, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                turn_key,
                prompt,
                output,
                json.dumps(_sanitize_endpoint_config(endpoint_config), ensure_ascii=False),
                created_at or _now(),
            ),
        )
        self._conn.commit()
        return int(cur.lastrowid)

    def set_turn_output(self, turn_id: int, output: str) -> None:
        """Record (or replace) the baseline output for a turn."""
        self._conn.execute(
            "UPDATE turn SET output = ? WHERE id = ?", (output, turn_id)
        )
        self._conn.commit()

    def insert_memory_row(
        self,
        *,
        turn_id: int,
        source: str,
        role: str,
        content: str,
        external_id: str | None = None,
        raw_json: dict[str, Any] | None = None,
        created_at: str | None = None,
    ) -> int:
        """Insert one normalized memory row attached to *turn_id*."""
        if source not in MEMORY_SOURCES:
            raise ValueError(
                f"unknown memory source {source!r}; expected one of {MEMORY_SOURCES}"
            )
        if role not in MEMORY_ROLES:
            raise ValueError(
                f"unknown memory role {role!r}; expected one of {MEMORY_ROLES}"
            )
        cur = self._conn.execute(
            """
            INSERT INTO memory_row
                (turn_id, source, external_id, role, content, raw_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                turn_id,
                source,
                external_id,
                role,
                content,
                json.dumps(raw_json or {}, ensure_ascii=False),
                created_at or _now(),
            ),
        )
        self._conn.commit()
        return int(cur.lastrowid)

    def insert_memory_rows(
        self, turn_id: int, rows: Iterable[dict[str, Any]]
    ) -> list[int]:
        """Bulk-insert normalized adapter rows; return the new ids in order.

        Each item is a MemoryRow-dict as produced by a
        :class:`ledgermem.adapters.base.MemoryAdapter`
        (keys: ``source``, ``role``, ``content``, ``external_id?``, ``raw_json?``).
        """
        ids: list[int] = []
        with self.transaction():
            for row in rows:
                ids.append(
                    self._conn.execute(
                        """
                        INSERT INTO memory_row
                            (turn_id, source, external_id, role, content, raw_json, created_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            turn_id,
                            row["source"],
                            row.get("external_id"),
                            row["role"],
                            row["content"],
                            json.dumps(row.get("raw_json") or {}, ensure_ascii=False),
                            row.get("created_at") or _now(),
                        ),
                    ).lastrowid
                )
        return [int(i) for i in ids]

    def insert_influence(
        self,
        *,
        turn_id: int,
        memory_row_id: int,
        delta_kind: str,
        delta_score: float,
        confidence: float,
        verdict: str,
        ablated_output: str = "",
        created_at: str | None = None,
    ) -> int:
        """Insert (or replace) one ablation result for a (turn, row) pair."""
        if delta_kind not in DELTA_KINDS:
            raise ValueError(
                f"unknown delta_kind {delta_kind!r}; expected one of {DELTA_KINDS}"
            )
        if verdict not in DELTA_VERDICTS:
            raise ValueError(
                f"unknown verdict {verdict!r}; expected one of {DELTA_VERDICTS}"
            )
        cur = self._conn.execute(
            """
            INSERT INTO influence
                (turn_id, memory_row_id, delta_kind, delta_score, confidence,
                 verdict, ablated_output, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(turn_id, memory_row_id) DO UPDATE SET
                delta_kind     = excluded.delta_kind,
                delta_score    = excluded.delta_score,
                confidence     = excluded.confidence,
                verdict        = excluded.verdict,
                ablated_output = excluded.ablated_output,
                created_at     = excluded.created_at
            """,
            (
                turn_id,
                memory_row_id,
                delta_kind,
                float(delta_score),
                float(confidence),
                verdict,
                ablated_output,
                created_at or _now(),
            ),
        )
        self._conn.commit()
        return int(cur.lastrowid)

    # -- queries ------------------------------------------------------------

    def get_turn(self, turn_id: int) -> TurnRecord | None:
        row = self._conn.execute(
            "SELECT * FROM turn WHERE id = ?", (turn_id,)
        ).fetchone()
        return self._turn_from_row(row) if row else None

    def list_turns(self) -> list[TurnRecord]:
        rows = self._conn.execute(
            "SELECT * FROM turn ORDER BY id ASC"
        ).fetchall()
        return [self._turn_from_row(r) for r in rows]

    def get_memory_rows(self, turn_id: int) -> list[MemoryRowRecord]:
        rows = self._conn.execute(
            "SELECT * FROM memory_row WHERE turn_id = ? ORDER BY id ASC",
            (turn_id,),
        ).fetchall()
        return [self._memory_row_from_row(r) for r in rows]

    def get_influence(self, turn_id: int) -> list[InfluenceRecord]:
        """Return the influence rows for *turn_id*, highest delta first."""
        rows = self._conn.execute(
            """
            SELECT * FROM influence
            WHERE turn_id = ?
            ORDER BY delta_score DESC, id ASC
            """,
            (turn_id,),
        ).fetchall()
        return [self._influence_from_row(r) for r in rows]

    def get_ledger(self, turn_id: int) -> list[dict[str, Any]]:
        """Join memory rows with their influence, sorted by delta descending.

        This is the shape the ``ledger`` TUI (Stage C) renders: one entry per
        retrieved row with its content, source, and — when computed — its
        ablation verdict + delta. Rows without an influence record yet appear
        with ``verdict = None``.
        """
        rows = self._conn.execute(
            """
            SELECT
                m.id            AS row_id,
                m.source        AS source,
                m.external_id   AS external_id,
                m.role          AS role,
                m.content       AS content,
                i.delta_kind    AS delta_kind,
                i.delta_score   AS delta_score,
                i.confidence    AS confidence,
                i.verdict       AS verdict,
                i.ablated_output AS ablated_output
            FROM memory_row m
            LEFT JOIN influence i
                ON i.memory_row_id = m.id AND i.turn_id = m.turn_id
            WHERE m.turn_id = ?
            ORDER BY (i.delta_score IS NULL), i.delta_score DESC, m.id ASC
            """,
            (turn_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def inert_rows(self, turn_id: int) -> list[MemoryRowRecord]:
        """Return the memory rows judged ``unchanged`` (inert) for a turn.

        These are the rows ``ledgermem prune --dry-run`` would list — safe to
        drop from the source store because removing them did not move the
        output. ``degenerate`` rows are deliberately excluded (they are
        unresolved, not proven inert).
        """
        rows = self._conn.execute(
            """
            SELECT m.* FROM memory_row m
            JOIN influence i
                ON i.memory_row_id = m.id AND i.turn_id = m.turn_id
            WHERE m.turn_id = ? AND i.verdict = 'unchanged'
            ORDER BY i.delta_score ASC, m.id ASC
            """,
            (turn_id,),
        ).fetchall()
        return [self._memory_row_from_row(r) for r in rows]

    # -- row -> dataclass ---------------------------------------------------

    @staticmethod
    def _turn_from_row(row: sqlite3.Row) -> TurnRecord:
        return TurnRecord(
            id=row["id"],
            turn_key=row["turn_key"],
            prompt=row["prompt"],
            output=row["output"],
            endpoint_config=json.loads(row["endpoint_config"] or "{}"),
            created_at=row["created_at"],
        )

    @staticmethod
    def _memory_row_from_row(row: sqlite3.Row) -> MemoryRowRecord:
        return MemoryRowRecord(
            id=row["id"],
            turn_id=row["turn_id"],
            source=row["source"],
            external_id=row["external_id"],
            role=row["role"],
            content=row["content"],
            raw_json=json.loads(row["raw_json"] or "{}"),
            created_at=row["created_at"],
        )

    @staticmethod
    def _influence_from_row(row: sqlite3.Row) -> InfluenceRecord:
        return InfluenceRecord(
            id=row["id"],
            turn_id=row["turn_id"],
            memory_row_id=row["memory_row_id"],
            delta_kind=row["delta_kind"],
            delta_score=row["delta_score"],
            confidence=row["confidence"],
            verdict=row["verdict"],
            ablated_output=row["ablated_output"],
            created_at=row["created_at"],
        )


def open_store(path: str | Path = ":memory:") -> LedgerStore:
    """Convenience module-level opener mirroring :meth:`LedgerStore.open`."""
    return LedgerStore.open(path)
