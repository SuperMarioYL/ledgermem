"""LedgerMem command-line interface.

Commands:
    capture   Capture one real agent turn (prompt + retrieved rows + endpoint
              config) into a LedgerMem trace / ledger.
    replay    Run baseline + leave-one-out ablation over the retrieved rows and
              persist per-row influence to the ledger; prints the shock number.
    ledger    Open the Textual per-turn memory-influence ledger UI.
    prune     List the inert memory row ids that could be dropped from the store
              (``--dry-run`` only in v0.1 — LedgerMem reports, the human prunes).

Stage A ships the CLI skeleton and the fully-functional core infra
(``store`` / ``replay_client`` / ``metrics`` / ``adapters.base``). The milestone
modules that these commands drive — ``capture``, ``ablation``, ``tui`` — arrive
in later stages, so they are imported *lazily* inside each command. That keeps
``import ledgermem.cli`` (and ``ledgermem --help``) working today; a command
whose backing module is not present yet exits with a clear, actionable message
instead of an ImportError traceback.
"""

from __future__ import annotations

import sys

import click

from ledgermem import __version__

DEFAULT_LEDGER_PATH = "ledger.db"

# Lazy-import guard message: emitted when a milestone module is not present yet.
_PENDING_MSG = (
    "`ledgermem {cmd}` is not available in this build yet "
    "(the {module} module ships in a later milestone). "
    "The core library (store / replay_client / metrics / adapters) is usable now."
)


def _load(module: str, cmd: str):
    """Import a milestone module lazily, degrading gracefully if it is absent.

    Returns the imported module, or raises a Click abort with a friendly hint if
    the module has not been implemented in this build yet.
    """
    try:
        return __import__(f"ledgermem.{module}", fromlist=["_"])
    except ImportError:
        raise click.ClickException(_PENDING_MSG.format(cmd=cmd, module=module))


@click.group(
    context_settings={"help_option_names": ["-h", "--help"]},
    help="LedgerMem — prove which stored memory rows actually changed an agent's action.",
)
@click.version_option(__version__, prog_name="ledgermem")
def cli() -> None:
    """Root command group."""


@cli.command()
@click.argument("trace", type=click.Path(dir_okay=False))
@click.option(
    "--ledger",
    "ledger_path",
    default=DEFAULT_LEDGER_PATH,
    show_default=True,
    help="SQLite ledger file to write the captured turn into.",
)
@click.option(
    "--source",
    type=click.Choice(["claude-mem", "mem0"]),
    default=None,
    help="Native store the memory rows were exported from (for hand-transformed traces).",
)
def capture(trace: str, ledger_path: str, source: str | None) -> None:
    """Capture one agent turn (prompt + retrieved rows + endpoint config) into the ledger."""
    module = _load("capture", "capture")
    module.run_capture(trace=trace, ledger_path=ledger_path, source=source)


@cli.command()
@click.argument("trace", type=click.Path(dir_okay=False))
@click.option("--ledger", "ledger_path", default=DEFAULT_LEDGER_PATH, show_default=True,
              help="SQLite ledger file to write influence results into.")
@click.option("--seed", type=int, default=42, show_default=True,
              help="Fixed decoding seed for deterministic replay.")
@click.option("--temp", "temperature", type=float, default=0.0, show_default=True,
              help="Sampling temperature (0 = greedy) for deterministic replay.")
@click.option("--baseline-samples", type=int, default=3, show_default=True,
              help="How many baseline replays to run to estimate the noise floor.")
@click.option(
    "--kind",
    type=click.Choice(["edit_distance", "token_set_jaccard", "tool_call_diff", "token_logprob"]),
    default="edit_distance",
    show_default=True,
    help="Output-delta metric for each ablated row. token_logprob needs logprobs in the replay response.",
)
@click.option(
    "--ablation-samples", type=int, default=1, show_default=True,
    help="Re-runs per ablated row for multi-sample thresholding (the m1 kill-criterion robustness).",
)
def replay(
    trace: str,
    ledger_path: str,
    seed: int,
    temperature: float,
    baseline_samples: int,
    kind: str,
    ablation_samples: int,
) -> None:
    """Run baseline + leave-one-out ablation and print the shock number."""
    module = _load("ablation", "replay")
    module.run_replay(
        trace=trace,
        ledger_path=ledger_path,
        seed=seed,
        temperature=temperature,
        baseline_samples=baseline_samples,
        kind=kind,
        ablation_samples=ablation_samples,
    )


@cli.command()
@click.option("--ledger", "ledger_path", default=DEFAULT_LEDGER_PATH, show_default=True,
              help="SQLite ledger file to read.")
@click.option("--turn", "turn_id", type=int, default=None,
              help="Turn id to open (defaults to the most recent turn).")
def ledger(ledger_path: str, turn_id: int | None) -> None:
    """Open the Textual per-turn memory-influence ledger UI."""
    module = _load("tui", "ledger")
    module.run_ledger(ledger_path=ledger_path, turn_id=turn_id)


@cli.command()
@click.option("--ledger", "ledger_path", default=DEFAULT_LEDGER_PATH, show_default=True,
              help="SQLite ledger file to read.")
@click.option("--turn", "turn_id", type=int, default=None,
              help="Turn id to inspect (defaults to the most recent turn).")
@click.option("--dry-run/--no-dry-run", default=True, show_default=True,
              help="v0.1 only supports --dry-run: it reports inert rows, it never writes back.")
def prune(ledger_path: str, turn_id: int | None, dry_run: bool) -> None:
    """List the inert memory row ids a dev could safely drop from the store."""
    module = _load("ablation", "prune")
    module.run_prune(ledger_path=ledger_path, turn_id=turn_id, dry_run=dry_run)


def main(argv: list[str] | None = None) -> int:
    """Console-script entry point (``ledgermem = ledgermem.cli:main``)."""
    try:
        cli.main(args=argv, standalone_mode=False)
    except click.ClickException as exc:
        exc.show()
        return exc.exit_code
    except click.exceptions.Abort:
        click.echo("Aborted.", err=True)
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
