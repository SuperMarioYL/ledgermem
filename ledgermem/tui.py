"""Milestone m3 — the Textual per-turn memory-influence ledger UI.

``ledgermem ledger`` opens this UI on a persisted ledger. For one turn it shows
a table of every retrieved memory row, sorted by influence delta descending:

    * verdict   — ``changed`` (causal, green ✓), ``unchanged`` (inert, dim red,
                  a prune candidate), or ``degenerate`` (unresolved, amber).
    * delta     — the normalized 0..1 output distance when the row was held out.
    * confidence— how far above the decoding noise floor that delta sits.
    * source / role / a content preview, and the row id used by ``prune``.

The footer summarises the *shock number* — how many rows never mattered — and
lists the inert row ids so a screenshotter gets the payoff without leaving the
UI. Press ``i`` to filter to inert rows only, ``a`` to show all, ``q`` to quit.

Design constraints honoured here:

* **Reads only from the store.** The TUI never runs a replay; it renders what
  ``ledgermem replay`` already persisted (:meth:`LedgerStore.get_ledger`).
* **Degrades gracefully.** A turn with no ablation yet (every ``verdict`` is
  ``None``) renders as "not replayed yet" rather than crashing; an empty /
  missing ledger prints a friendly hint and exits 0.
* **Import-clean without a display.** Importing this module never constructs a
  Textual app, so ``import ledgermem.tui`` is safe during test collection even
  on a headless CI box. ``run_ledger`` is the only entry point that touches a
  terminal, and it falls back to a plain-text dump when no TTY is attached.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Sequence

from ledgermem.store import LedgerStore

# ---------------------------------------------------------------------------
# Verdict presentation (kept in one place so the TUI and the text fallback agree)
# ---------------------------------------------------------------------------

VERDICT_CHANGED = "changed"
VERDICT_UNCHANGED = "unchanged"
VERDICT_DEGENERATE = "degenerate"

#: verdict -> (glyph, human label, Rich/Textual colour, is-prune-candidate)
_VERDICT_STYLE: dict[str, tuple[str, str, str, bool]] = {
    VERDICT_CHANGED: ("✓", "causal", "green", False),
    VERDICT_UNCHANGED: ("·", "inert", "red", True),
    VERDICT_DEGENERATE: ("?", "unresolved", "yellow", False),
}
_NOT_REPLAYED = ("–", "not replayed", "grey58", False)


def _style_for(verdict: str | None) -> tuple[str, str, str, bool]:
    if verdict is None:
        return _NOT_REPLAYED
    return _VERDICT_STYLE.get(verdict, (verdict or "?", verdict or "?", "white", False))


def _preview(text: str, width: int = 60) -> str:
    """One-line, length-capped preview of a memory row's content."""
    flat = " ".join((text or "").split())
    if len(flat) > width:
        return flat[: width - 1] + "…"
    return flat


# ---------------------------------------------------------------------------
# Pure data assembly (no Textual import) — used by both the app and the fallback
# ---------------------------------------------------------------------------


def resolve_turn_id(store: LedgerStore, turn_id: int | None) -> int | None:
    """Return *turn_id*, or the most recent turn's id when *turn_id* is None."""
    if turn_id is not None:
        return turn_id
    turns = store.list_turns()
    return turns[-1].id if turns else None


def load_ledger(store: LedgerStore, turn_id: int) -> list[dict[str, Any]]:
    """Fetch the joined ledger rows for a turn (already sorted by delta desc)."""
    return store.get_ledger(turn_id)


def summarize(ledger: Sequence[dict[str, Any]]) -> dict[str, int]:
    """Tally verdict counts (plus ``not_replayed``) across ledger entries."""
    counts = {
        VERDICT_CHANGED: 0,
        VERDICT_UNCHANGED: 0,
        VERDICT_DEGENERATE: 0,
        "not_replayed": 0,
        "total": 0,
    }
    for entry in ledger:
        counts["total"] += 1
        verdict = entry.get("verdict")
        if verdict is None:
            counts["not_replayed"] += 1
        else:
            counts[verdict] = counts.get(verdict, 0) + 1
    return counts


def shock_line(ledger: Sequence[dict[str, Any]]) -> str:
    """The demo-able headline: how many retrieved rows never mattered."""
    counts = summarize(ledger)
    total = counts["total"]
    if counts["not_replayed"] == total and total:
        return f"{total} retrieved rows — not replayed yet (run `ledgermem replay`)."
    inert = counts[VERDICT_UNCHANGED]
    return (
        f"{inert} of {total} retrieved row{'s' if total != 1 else ''} "
        f"never mattered on this turn."
    )


def inert_row_ids(ledger: Sequence[dict[str, Any]]) -> list[int]:
    """Row ids judged inert — the ids ``ledgermem prune --dry-run`` reports."""
    return [
        int(e["row_id"])
        for e in ledger
        if e.get("verdict") == VERDICT_UNCHANGED
    ]


# ---------------------------------------------------------------------------
# Plain-text fallback (headless / piped / no-TTY)
# ---------------------------------------------------------------------------


def render_text(turn_id: int, ledger: Sequence[dict[str, Any]], *, ledger_path: str) -> str:
    """Render the ledger as a plain-text table (used when there is no TTY).

    This is what a ``ledgermem ledger | cat`` pipe or a CI capture sees, and it
    is exactly what the vhs demo tape records once, so the Textual chrome is not
    required to prove the payoff. *ledger_path* is echoed into the prune hint:
    ``prune --ledger`` defaults to ``ledger.db``, so a hint that omitted it would
    point a user at the wrong database whenever the ledger lives elsewhere.
    """
    lines: list[str] = []
    lines.append(f"memory-influence ledger — turn #{turn_id}")
    lines.append("=" * 72)
    header = f"{'':2} {'delta':>6}  {'conf':>5}  {'src/role':<20} {'row':>5}  content"
    lines.append(header)
    lines.append("-" * 72)
    for entry in ledger:
        glyph, label, _colour, _prune = _style_for(entry.get("verdict"))
        delta = entry.get("delta_score")
        conf = entry.get("confidence")
        delta_s = f"{delta:6.3f}" if isinstance(delta, (int, float)) else "   —  "
        conf_s = f"{conf:5.2f}" if isinstance(conf, (int, float)) else "  — "
        src_role = f"{entry.get('source', '?')}/{entry.get('role', '?')}"
        row_id = entry.get("row_id", "?")
        lines.append(
            f"{glyph:2} {delta_s}  {conf_s}  {src_role:<20} {row_id:>5}  "
            f"{_preview(entry.get('content', ''))}"
        )
    lines.append("-" * 72)
    lines.append(shock_line(ledger))
    inert = inert_row_ids(ledger)
    if inert:
        ids = ", ".join(f"#{i}" for i in inert)
        lines.append(f"prune candidates (inert): {ids}")
        lines.append(
            f"  -> list them: ledgermem prune --ledger {ledger_path} "
            f"--turn {turn_id} --dry-run"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Textual app (imported lazily inside run_ledger so module import stays cheap)
# ---------------------------------------------------------------------------


def _build_app(turn_id: int, ledger: list[dict[str, Any]]):
    """Construct the Textual ``App`` subclass. Imported lazily on purpose.

    Kept inside a function so ``import ledgermem.tui`` never pulls Textual's
    heavier app machinery during test collection — only ``run_ledger`` does,
    and only when a TTY is present.
    """
    from rich.text import Text
    from textual.app import App, ComposeResult
    from textual.binding import Binding
    from textual.containers import Vertical
    from textual.widgets import DataTable, Footer, Header, Static

    counts = summarize(ledger)
    shock = shock_line(ledger)

    class LedgerApp(App):
        """Per-turn memory-influence ledger."""

        TITLE = "LedgerMem"
        SUB_TITLE = f"turn #{turn_id} — memory-influence ledger"

        CSS = """
        Screen { background: $surface; }
        #shock {
            padding: 1 2;
            content-align: center middle;
            text-style: bold;
            color: $text;
        }
        #hint { padding: 0 2 1 2; color: $text-muted; }
        DataTable { height: 1fr; }
        """

        BINDINGS = [
            Binding("q", "quit", "Quit"),
            Binding("i", "show_inert", "Inert only"),
            Binding("a", "show_all", "Show all"),
        ]

        def __init__(self) -> None:
            super().__init__()
            self._all = ledger
            self._inert_only = False

        def compose(self) -> ComposeResult:
            yield Header(show_clock=False)
            with Vertical():
                yield Static(Text(shock, style="bold"), id="shock")
                yield Static(
                    f"causal {counts[VERDICT_CHANGED]}   "
                    f"inert {counts[VERDICT_UNCHANGED]}   "
                    f"unresolved {counts[VERDICT_DEGENERATE]}   "
                    f"pending {counts['not_replayed']}    "
                    "· keys: [i] inert only  [a] all  [q] quit",
                    id="hint",
                )
                yield DataTable(id="ledger", zebra_stripes=True, cursor_type="row")
            yield Footer()

        def on_mount(self) -> None:
            table: DataTable = self.query_one("#ledger", DataTable)
            table.add_columns("", "delta", "conf", "source/role", "row#", "content")
            self._populate(table)

        def _rows_to_show(self) -> list[dict[str, Any]]:
            if self._inert_only:
                return [e for e in self._all if e.get("verdict") == VERDICT_UNCHANGED]
            return self._all

        def _populate(self, table: DataTable) -> None:
            table.clear()
            for entry in self._rows_to_show():
                glyph, label, colour, _prune = _style_for(entry.get("verdict"))
                delta = entry.get("delta_score")
                conf = entry.get("confidence")
                delta_s = f"{delta:.3f}" if isinstance(delta, (int, float)) else "—"
                conf_s = f"{conf:.2f}" if isinstance(conf, (int, float)) else "—"
                verdict_cell = Text(f"{glyph} {label}", style=colour)
                content = _preview(entry.get("content", ""))
                # Dim inert rows; a subtle style carries the "prune me" signal.
                content_cell = (
                    Text(content, style="dim red")
                    if entry.get("verdict") == VERDICT_UNCHANGED
                    else Text(content)
                )
                table.add_row(
                    verdict_cell,
                    delta_s,
                    conf_s,
                    f"{entry.get('source', '?')}/{entry.get('role', '?')}",
                    str(entry.get("row_id", "?")),
                    content_cell,
                )

        def action_show_inert(self) -> None:
            self._inert_only = True
            self._populate(self.query_one("#ledger", DataTable))

        def action_show_all(self) -> None:
            self._inert_only = False
            self._populate(self.query_one("#ledger", DataTable))

    return LedgerApp()


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def run_ledger(*, ledger_path: str, turn_id: int | None = None) -> int:
    """Open the memory-influence ledger UI for one turn.

    CLI entry point for ``ledgermem ledger`` (see :mod:`ledgermem.cli`).

    * With a TTY, launches the Textual app.
    * Without a TTY (piped output, CI, the vhs demo capturing stdout), prints
      the plain-text table instead so the payoff is always visible.

    Returns 0 on success, 1 when the ledger has no turns to show.
    """
    import click

    path = Path(ledger_path)
    if not path.exists():
        click.echo(
            f"no ledger at {ledger_path} — run `ledgermem replay <trace.jsonl>` "
            f"first to build one.",
            err=True,
        )
        return 1

    store = LedgerStore.open(ledger_path)
    try:
        resolved = resolve_turn_id(store, turn_id)
        if resolved is None:
            click.echo(
                f"ledger {ledger_path} has no turns yet — run `ledgermem replay` "
                f"first.",
                err=True,
            )
            return 1
        if store.get_turn(resolved) is None:
            # An explicit --turn that does not exist must be an error, not an
            # empty table: get_ledger returns [] for an unknown id and the
            # callers below would report "no retrieved rows to show" for a turn
            # that was never captured. Mirrors ``prune``'s unknown-turn guard.
            click.echo(f"no turn #{resolved} found in {ledger_path}.", err=True)
            return 1
        ledger = load_ledger(store, resolved)
    finally:
        store.close()

    if not ledger:
        click.echo(f"turn #{resolved} has no retrieved rows to show.", err=True)
        return 1

    # Headless / piped: emit the text table and return (keeps the demo + CI
    # deterministic and lets `ledgermem ledger | less` work).
    if not sys.stdout.isatty():
        click.echo(render_text(resolved, ledger, ledger_path=ledger_path))
        return 0

    try:
        app = _build_app(resolved, ledger)
    except Exception as exc:  # pragma: no cover - defensive: textual import/runtime
        click.echo(
            f"could not start the TUI ({exc}); falling back to text output.\n",
            err=True,
        )
        click.echo(render_text(resolved, ledger, ledger_path=ledger_path))
        return 0

    app.run()
    return 0
