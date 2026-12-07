"""The ``MemoryAdapter`` extension seam.

LedgerMem attributes an *existing* retrieval; it never retrieves. So every
memory store (claude-mem, mem0, or any dump a user can produce) reaches the
ledger through one narrow contract: read the store's native export and hand back
LedgerMem's own normalized per-row objects, one dict per retrieved row.

A normalized row (``MemoryRowDict``) is exactly what
:meth:`ledgermem.store.LedgerStore.insert_memory_rows` consumes::

    {
        "source":      "claude-mem" | "mem0",  # the origin store
        "role":        "observation" | "summary" | "prompt",
        "content":     "<text as injected into the prompt>",
        "external_id": "<native id in the store, for prune>",   # optional
        "raw_json":    {...},                                    # optional verbatim row
    }

``content`` is the single most important field: it is the row's text *as it was
injected into the prompt*. No store has a field literally named ``content`` — the
adapter MAPS it from the store's native field, and the mapping differs per row
type (see the two concrete adapters below). ``source`` and ``role`` must be
values from :data:`ledgermem.store.MEMORY_SOURCES` / ``MEMORY_ROLES``.

Concrete adapters (implemented in Stage B)
------------------------------------------

**claude-mem** — parses the pretty-printed ``export.json`` emitted by
claude-mem's ``export`` command, shaped::

    { exportedAt, exportedAtEpoch, query, project,
      totalObservations, totalSessions, totalSummaries, totalPrompts,
      observations[], sessions[], summaries[], prompts[] }

Note ``sessions[]`` is SDK-session *metadata*, NOT a retrieved row — skip it.
The two memory row types map differently, and both are snake_case DB rows:

* ``observations[]`` are ``ObservationRow``. ``content`` = ``text`` falling back
  to ``narrative``. Fields:
  ``id`` (number), ``memory_session_id``, ``project``, ``text``, ``type``,
  ``title``, ``subtitle``, ``facts`` (string|null, JSON-encoded),
  ``narrative``, ``concepts`` (string|null, JSON-encoded), ``files_read``,
  ``files_modified``, ``prompt_number``, ``discovery_tokens``, ``created_at``,
  ``created_at_epoch``. ``facts``/``concepts`` are JSON-*encoded strings*, not
  native arrays — ``json.loads`` them, guarding ``null``.  role = ``observation``.

* ``summaries[]`` are ``SessionSummaryRow`` and have **NO** ``text``/``narrative``
  field. ``content`` must be selected/concatenated from
  ``request`` / ``investigated`` / ``learned`` / ``completed`` / ``next_steps`` /
  ``notes`` — a ``text``-only mapping would silently drop *every* summary.
  role = ``summary``.

* ``prompts[]`` map to role = ``prompt``.

**mem0** — parses a ``get_all()`` result, which is a dict ``{"results": [...]}``
(NOT a bare list). Each item is ``{ id, memory, metadata, created_at }``;
``content`` = the item's ``memory`` field, ``external_id`` = ``id``,
role = ``observation``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, TypedDict


class MemoryRowDict(TypedDict, total=False):
    """LedgerMem's normalized per-row shape (see module docstring)."""

    source: str        # required — one of ledgermem.store.MEMORY_SOURCES
    role: str          # required — one of ledgermem.store.MEMORY_ROLES
    content: str       # required — text as injected into the prompt
    external_id: str   # optional — native store id (for prune)
    raw_json: dict[str, Any]  # optional — verbatim source row


class MemoryAdapter(ABC):
    """Normalize a store's native export into LedgerMem memory rows.

    Subclasses implement :meth:`load_rows`, mapping the store's fields onto the
    ``MemoryRowDict`` contract. The adapter is the ONE extension seam: adding a
    new store means adding one subclass, nothing else in the pipeline changes.
    """

    #: The store kind this adapter reads; one of ``ledgermem.store.MEMORY_SOURCES``.
    source: str = ""

    @abstractmethod
    def load_rows(self, source_path: str | Path) -> list[MemoryRowDict]:
        """Read the export at *source_path* and return normalized memory rows.

        Implementations MUST:
          * tag every row with ``source`` and a valid ``role``,
          * map ``content`` from the store's real field (never assume a literal
            ``content`` key exists),
          * preserve the native id in ``external_id`` so ``prune`` can point the
            user back at the exact rows to drop,
          * keep the verbatim row in ``raw_json`` for debugging.
        """
        raise NotImplementedError

    def __repr__(self) -> str:  # pragma: no cover - trivial
        return f"<{type(self).__name__} source={self.source!r}>"


def export_section(
    value: Any, *, store: str, field: str
) -> list[dict[str, Any]]:
    """Validate one section of a native export as a list of JSON objects.

    ``None`` (a section the export omits) reads as an empty list; a present
    value that is not a list, or an element that is not a JSON object, raises
    ``ValueError`` naming the store/field/index. The concrete adapters call this
    instead of ``.get``-ing straight into an unvalidated export: a JSON array,
    a string section, or a ``null`` element is accepted by ``json.loads`` and
    then crashes with ``AttributeError``, which is not in
    :func:`ledgermem.capture.load_trace`'s caught tuple, so the CLI would print
    a raw traceback instead of its one-line ``ClickException``.
    """
    if value is None:
        return []
    if not isinstance(value, list):
        raise ValueError(
            f"{store} export field {field!r} must be a list, "
            f"got {type(value).__name__}"
        )
    for index, item in enumerate(value):
        if not isinstance(item, dict):
            raise ValueError(
                f"{store} export {field}[{index}] must be a JSON object, "
                f"got {type(item).__name__}"
            )
    return value


def text_field(value: Any) -> str:
    """Coerce a native text field to the ``str`` content contract.

    ``None`` -> ``""``; a non-string value (a number, a nested object) ->
    ``str(value)``. Adapters concatenate and ``.strip()`` this text, so a
    JSON-typed field that is not a string must not raise ``AttributeError``
    mid-export; the row is still mapped (never silently dropped) with the
    best available textual form.
    """
    if value is None:
        return ""
    return value if isinstance(value, str) else str(value)
