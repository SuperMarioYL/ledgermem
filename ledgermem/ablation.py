"""Milestone m2 — leave-one-out replay ablation + the influence ledger.

``run_replay`` is the heart of LedgerMem. Given a captured trace it:

1. runs the baseline turn ``baseline_samples`` times (temperature-0 / fixed-seed)
   to estimate the decoding **noise floor** (:func:`ledgermem.metrics.noise_floor`);
2. for each retrieved memory row, re-runs the turn with exactly that row held
   out — a *leave-one-out ablation* — and classifies the output delta against
   the noise floor (:func:`ledgermem.metrics.classify_delta` /
   :func:`multi_sample_verdict`, so a single noisy re-run cannot flip a verdict);
3. persists Turn / MemoryRow / Influence to SQLite; and
4. prints the **shock number** — "N of M retrieved rows never mattered".

``run_prune`` surfaces the inert (``verdict == unchanged``) rows for a turn.
It only reports (``--dry-run``); LedgerMem never writes back into the store.

The replay client is injected (``client_factory``) so the whole ablation is
testable offline with a deterministic stub — no network required.
"""

from __future__ import annotations

from typing import Any, Callable, Protocol, Sequence

import click

from ledgermem.adapters.jsonl import Trace
from ledgermem.capture import load_trace, warn_endpoint_credentials
from ledgermem.metrics import (
    VERDICT_CHANGED,
    VERDICT_DEGENERATE,
    VERDICT_UNCHANGED,
    DeltaResult,
    NoiseFloor,
    classify_delta,
    multi_sample_verdict,
    noise_floor,
)
from ledgermem.replay_client import ChatResult, ReplayClient, ReplayConfig, ReplayError
from ledgermem.store import LedgerStore, MemoryRowRecord

DEFAULT_DELTA_KIND = "edit_distance"

#: The ``token_logprob`` delta needs per-token logprobs in the replay response,
#: so the ablation engine asks the replay client for them (opt-in via
#: ``--kind token_logprob``). ``top_logprobs`` is set so OpenAI-compatible
#: endpoints that only populate ``choices[0].logprobs.content`` when a
#: top-N is requested still surface the chosen token's logprob.
_LOGPROB_OVERRIDES = {"logprobs": True, "top_logprobs": 1}


class _CompleterProto(Protocol):
    """The single method :func:`ablate_turn` needs from a replay client."""

    def complete(
        self, messages: list[dict[str, str]], **overrides: Any
    ) -> ChatResult: ...


# ---------------------------------------------------------------------------
# Pure ablation engine (no store, no CLI — trivially testable)
# ---------------------------------------------------------------------------


def _complete(
    client: _CompleterProto, messages: list[dict[str, str]], kind: str
) -> ChatResult:
    """Run one replay completion, requesting logprobs when kind needs them.

    ``token_logprob`` is the only kind that reads logprobs off the response;
    every other kind (and the default) calls ``complete`` with no overrides,
    so the default behavior is unchanged (opt-in via ``--kind token_logprob``).
    """
    if kind == "token_logprob":
        return client.complete(messages, **_LOGPROB_OVERRIDES)
    return client.complete(messages)


def _carrier(chat: ChatResult, kind: str) -> Any:
    """The delta carrier a metric reads for *kind*: logprobs or text.

    ``token_logprob`` compares the parsed per-token logprob sequences
    (``ChatResult.logprobs``); every other kind compares the assistant
    ``text``. The persisted ``ablated_output`` (stored on the influence row)
    is always the ``text`` — see :func:`ablate_turn`.
    """
    if kind == "token_logprob":
        return chat.logprobs
    return chat.text


def ablate_turn(
    trace: Trace,
    client: _CompleterProto,
    *,
    baseline_samples: int = 3,
    ablation_samples: int = 1,
    kind: str = DEFAULT_DELTA_KIND,
) -> tuple[str, NoiseFloor, list[tuple[int, DeltaResult, str]]]:
    """Run baseline + full leave-one-out ablation over ``trace.rows``.

    Returns ``(baseline_output, floor, results)`` where ``results`` is one tuple
    per row: ``(row_index, DeltaResult, last_ablated_output)``. ``row_index`` is
    the 0-based position in ``trace.rows`` (so the caller can map it back to the
    persisted memory-row id). ``last_ablated_output`` is always the ablated
    assistant ``text`` (what gets persisted on the influence row) — even for the
    ``token_logprob`` kind, whose delta is computed from the parsed logprobs,
    not the text.

    * ``baseline_samples`` (>=2 recommended) sets how many baseline replays feed
      the noise floor. The first baseline output is the one deltas compare to.
    * ``ablation_samples`` re-runs each ablation R times so
      :func:`multi_sample_verdict` can reject single-sample noise.
    """
    if baseline_samples < 1:
        raise ValueError("baseline_samples must be >= 1")
    if ablation_samples < 1:
        raise ValueError("ablation_samples must be >= 1")

    base_messages = trace.messages()
    base_chats = [_complete(client, base_messages, kind) for _ in range(baseline_samples)]
    baseline_output = base_chats[0].text
    baseline_carrier = _carrier(base_chats[0], kind)
    baseline_carriers = [_carrier(c, kind) for c in base_chats]
    # Fail loud, not silent: an endpoint that accepts logprobs=True but returns
    # logprobs:null / omits choices[0].logprobs.content (common for the
    # non-OpenAI deployments LedgerMem targets — DeepSeek/Qwen/Kimi/GLM,
    # vLLM/proxy configs) surfaces an empty carrier. token_logprob_distance([],
    # []) returns 0.0 and classify_delta skips the degenerate branch because the
    # baseline is ALSO empty, so EVERY ablated row would read inert — a silent
    # false-inert ledger claiming nothing mattered, with no warning. Raise now
    # so run_replay surfaces it as a ClickException (the operator is told the
    # endpoint returned no logprobs) instead of producing an all-inert ledger.
    if kind == "token_logprob" and not baseline_carriers[0]:
        raise ValueError(
            "the endpoint did not return logprobs; token_logprob cannot be "
            "computed — verify the endpoint supports logprobs=True"
        )
    floor = noise_floor(baseline_carriers, kind=kind)

    results: list[tuple[int, DeltaResult, str]] = []
    for idx in range(len(trace.rows)):
        ablated_rows = [r for j, r in enumerate(trace.rows) if j != idx]
        messages = trace.messages(rows=ablated_rows)
        sample_chats = [_complete(client, messages, kind) for _ in range(ablation_samples)]
        sample_carriers = [_carrier(c, kind) for c in sample_chats]
        if ablation_samples == 1:
            result = classify_delta(baseline_carrier, sample_carriers[0], floor, kind=kind)
        else:
            result = multi_sample_verdict(baseline_carrier, sample_carriers, floor, kind=kind)
        # Persist the ablated assistant text (never the logprob carrier) so the
        # influence row's ablated_output TEXT column stays a human-readable reply.
        results.append((idx, result, sample_chats[-1].text))

    return baseline_output, floor, results


def summarize(results: Sequence[tuple[int, DeltaResult, str]]) -> dict[str, int]:
    """Tally verdict counts across ablation results."""
    counts = {VERDICT_CHANGED: 0, VERDICT_UNCHANGED: 0, VERDICT_DEGENERATE: 0}
    for _, result, _ in results:
        counts[result.verdict] = counts.get(result.verdict, 0) + 1
    return counts


def shock_line(results: Sequence[tuple[int, DeltaResult, str]]) -> str:
    """Render the demo-able shock number.

    e.g. "9 of 12 retrieved rows never mattered on this turn."
    """
    total = len(results)
    if total == 0:
        # No rows were ablated, so no row was shown inert. A "0 of 0 ... never
        # mattered" headline would read as an all-clear for a turn that was
        # never measured (a captured turn with no retrieved rows, or a native
        # export whose only records were the skipped sessions[] metadata).
        return (
            "No retrieved memory rows were ablated — nothing to report "
            "(a turn with no rows cannot prove any row inert)."
        )
    counts = summarize(results)
    inert = counts[VERDICT_UNCHANGED]
    return (
        f"{inert} of {total} retrieved row{'s' if total != 1 else ''} "
        f"never mattered on this turn."
    )


# ---------------------------------------------------------------------------
# CLI entry points (persist to SQLite, print the shock number)
# ---------------------------------------------------------------------------


def _default_client_factory(trace: Trace, seed: int, temperature: float) -> ReplayClient:
    """Build a real replay client from a trace's endpoint config + CLI overrides."""
    endpoint = trace.endpoint or {}
    config = ReplayConfig.from_env(
        base_url=endpoint.get("base_url"),
        model=endpoint.get("model"),
        seed=seed,
        temperature=temperature,
    )
    return ReplayClient(config)


def run_replay(
    *,
    trace: str,
    ledger_path: str,
    source: str | None = None,
    seed: int = 42,
    temperature: float = 0.0,
    baseline_samples: int = 3,
    ablation_samples: int = 1,
    kind: str = DEFAULT_DELTA_KIND,
    client_factory: Callable[[Trace, int, float], _CompleterProto] | None = None,
) -> int:
    """Run the full ablation, persist it, and print the shock number.

    CLI entry point for ``ledgermem replay``. ``client_factory`` is injected in
    tests with a deterministic stub so the whole flow runs offline; in
    production it defaults to a real :class:`ReplayClient` over the trace's
    configured OpenAI-compatible endpoint.

    ``source`` selects the input shape with the same loader ``capture`` uses:
    omitted -> a LedgerMem trace JSONL; ``claude-mem`` / ``mem0`` -> that store's
    native export (rows normalized by the adapter, prompt/endpoint read from the
    optional sibling ``<trace>.turn.json``). Both shapes therefore reach the
    ablation by one path, so the ``capture`` -> ``replay`` handoff works for a
    native export too.

    Returns the persisted turn id.
    """
    # Surface a missing/malformed trace (file-not-found, bad JSON, no turn
    # record, a row missing source/role/content — validated in read_trace) as
    # a one-line ClickException, not a raw traceback. cli.main catches only
    # ClickException/Abort, and the trace CLI arg is click.Path(exists=False),
    # so without this guard the error escapes as a Python traceback. Same
    # broken-error-path class the v0.4.0 ReplayError fix closed for endpoint
    # failures. The guard is BEFORE the client factory so a malformed trace
    # fails fast before any endpoint call.
    try:
        parsed = load_trace(trace, source)
    except (ValueError, KeyError, FileNotFoundError) as exc:
        raise click.ClickException(str(exc)) from exc
    # Defense in depth on top of the silent store-boundary strip: warn when the
    # trace endpoint carries an unused credential-shaped field (the key is read
    # from LEDGERMEM_API_KEY, never from the trace). insert_turn still strips it.
    warn_endpoint_credentials(parsed.endpoint)
    if not parsed.prompt.strip():
        # A native export without its <export>.turn.json sidecar (or a trace
        # with a blank prompt) still replays, but the baseline answers an empty
        # question — say so rather than printing an authoritative-looking shock
        # number. capture emits the same warning on the way in.
        click.echo(
            "warning: this turn has an empty prompt; the ablated outputs "
            "compare an empty question, so the shock number is not meaningful "
            "until the trace's prompt is set.",
            err=True,
        )
    factory = client_factory or _default_client_factory

    client = factory(parsed, seed, temperature)
    close = getattr(client, "close", None)
    try:
        baseline_output, floor, results = ablate_turn(
            parsed,
            client,
            baseline_samples=baseline_samples,
            ablation_samples=ablation_samples,
            kind=kind,
        )
    except (ReplayError, ValueError) as exc:
        # Surface endpoint failures (transport error, non-2xx status, malformed
        # body) AND ablation-layer ValueErrors — notably the token_logprob
        # guard that fires when an endpoint accepts logprobs=True but returns
        # no logprobs (DeepSeek/Qwen/Kimi/GLM, vLLM/proxy configs) — as a
        # one-line ClickException the CLI prints cleanly, instead of a raw
        # traceback. Same ClickException-surfacing pattern ``_load`` already
        # uses. The ``finally`` below still closes the client.
        raise click.ClickException(str(exc)) from exc
    finally:
        if callable(close):
            close()

    # Persist the seed/temperature the replay ACTUALLY used. The default
    # factory builds ReplayConfig from the CLI seed/temperature (it ignores any
    # seed baked into the trace endpoint), so the ledger must record those
    # values, not the trace's stale one — otherwise a replayer reproducing from
    # the ledger would use the wrong seed. When the client exposes a resolved
    # config, prefer it (it reflects what the client used); fall back to the CLI
    # seed/temperature for stub clients without a ``config`` attribute.
    resolved_cfg = getattr(client, "config", None)
    endpoint = dict(parsed.endpoint or {})
    if resolved_cfg is not None and hasattr(resolved_cfg, "to_endpoint_dict"):
        resolved = resolved_cfg.to_endpoint_dict()
        endpoint["seed"] = resolved["seed"]
        endpoint["temperature"] = resolved["temperature"]
        endpoint.setdefault("base_url", resolved.get("base_url"))
        endpoint.setdefault("model", resolved.get("model"))
    else:
        endpoint["seed"] = seed
        endpoint["temperature"] = temperature

    # -- persist ------------------------------------------------------------
    store = LedgerStore.open(ledger_path)
    try:
        turn_id = store.insert_turn(
            prompt=parsed.prompt,
            output=baseline_output,
            endpoint_config=endpoint,
            turn_key=parsed.turn_key,
        )
        row_ids = store.insert_memory_rows(turn_id, parsed.rows) if parsed.rows else []
        for idx, result, ablated_output in results:
            store.insert_influence(
                turn_id=turn_id,
                memory_row_id=row_ids[idx],
                delta_kind=result.kind,
                delta_score=result.delta_score,
                confidence=result.confidence,
                verdict=result.verdict,
                ablated_output=ablated_output,
            )
    except (ValueError, KeyError, FileNotFoundError) as exc:
        # The persist block was a bare try/finally with no except, so a
        # malformed row reaching the bulk insert (a hand-edited trace that
        # slipped past read_trace validation) raised a raw KeyError/ValueError
        # AFTER the full N+1 ablation had already run. read_trace now validates
        # row fields at load, but keep the guard here as defense in depth so
        # any residual persist-layer error is a clean ClickException, not a
        # traceback. The finally still closes the store (no resource leak).
        raise click.ClickException(str(exc)) from exc
    finally:
        store.close()

    _print_replay_report(turn_id, floor, results, ledger_path)
    return turn_id


def _print_replay_report(
    turn_id: int,
    floor: NoiseFloor,
    results: Sequence[tuple[int, DeltaResult, str]],
    ledger_path: str,
) -> None:
    counts = summarize(results)
    click.echo(f"Turn #{turn_id} — {len(results)} retrieved rows ablated")
    click.echo(
        f"  noise floor: {floor.value:.4f} "
        f"(mean {floor.mean:.4f}, spread {floor.spread:.4f}, "
        f"{floor.samples} baseline samples)"
    )
    click.echo(
        f"  causal: {counts[VERDICT_CHANGED]}  "
        f"inert: {counts[VERDICT_UNCHANGED]}  "
        f"unresolved: {counts[VERDICT_DEGENERATE]}"
    )
    click.echo("")
    click.secho(shock_line(results), bold=True)
    click.echo("")
    click.echo(f"  ledger written to {ledger_path}")
    click.echo(f"  open it: ledgermem ledger --ledger {ledger_path} --turn {turn_id}")
    click.echo(
        f"  list inert rows: ledgermem prune --ledger {ledger_path} "
        f"--turn {turn_id} --dry-run"
    )


def _resolve_turn_id(store: LedgerStore, turn_id: int | None) -> int | None:
    """Return *turn_id*, or the most recent turn's id when *turn_id* is None."""
    if turn_id is not None:
        return turn_id
    turns = store.list_turns()
    return turns[-1].id if turns else None


def run_prune(
    *,
    ledger_path: str,
    turn_id: int | None = None,
    dry_run: bool = True,
) -> list[MemoryRowRecord]:
    """List the inert memory row ids a dev could safely drop from the store.

    CLI entry point for ``ledgermem prune``. Supports ``--dry-run`` only
    (report, never write back). Returns the inert :class:`MemoryRowRecord` list.
    """
    if not dry_run:
        raise click.ClickException(
            "ledgermem prune only supports --dry-run: it reports the "
            "inert rows for you to remove in your own store; it never writes back."
        )

    store = LedgerStore.open(ledger_path)
    try:
        resolved = _resolve_turn_id(store, turn_id)
        if resolved is None:
            raise click.ClickException(
                f"no turns found in {ledger_path}; run `ledgermem replay` first."
            )
        if store.get_turn(resolved) is None:
            # An explicit --turn that does not exist must be an error, not an
            # empty report: inert_rows returns [] for an unknown id and the
            # report below would falsely claim "every retrieved row moved the
            # output" for a turn that has no rows at all.
            raise click.ClickException(f"no turn #{resolved} found in {ledger_path}.")
        if not store.get_influence(resolved):
            # The turn exists but was never ablated (or captured no rows).
            # The report's "every retrieved row moved the output" claim would
            # be unmeasured rather than proven — say so instead.
            rows = store.get_memory_rows(resolved)
            if not rows:
                click.echo(
                    f"Turn #{resolved}: no retrieved memory rows and no "
                    f"ablation results — nothing to prune."
                )
            else:
                click.echo(
                    f"Turn #{resolved}: not replayed yet — {len(rows)} retrieved "
                    f"row{'s' if len(rows) != 1 else ''} with no ablation "
                    f"results; run `ledgermem replay` first."
                )
            return []
        inert = store.inert_rows(resolved)
        _print_prune_report(resolved, inert)
        return inert
    finally:
        store.close()


def _print_prune_report(turn_id: int, inert: Sequence[MemoryRowRecord]) -> None:
    if not inert:
        click.echo(
            f"Turn #{turn_id}: no inert rows — every retrieved row moved the "
            f"output (or is unresolved). Nothing to prune."
        )
        return
    click.echo(
        f"Turn #{turn_id}: {len(inert)} inert row"
        f"{'s' if len(inert) != 1 else ''} you could drop from the store "
        f"(dry-run — LedgerMem writes nothing back):"
    )
    for row in inert:
        ext = f" (source id {row.external_id})" if row.external_id else ""
        preview = row.content.replace("\n", " ")
        if len(preview) > 72:
            preview = preview[:69] + "..."
        click.echo(f"  - [{row.source}/{row.role}] row #{row.id}{ext}: {preview}")
