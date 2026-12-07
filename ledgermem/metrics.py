"""Output-delta metrics + noise-floor thresholding — the falsifier core.

This is the module the m1 spike (``m1_spike_replay_determinism``) validates:
given a baseline output and an ablated output (produced by re-running the turn
with one memory row removed), quantify *how much* the output moved, and — this
is the load-bearing part — decide whether that movement is real influence or
just decoding noise.

Two pure delta functions:

* :func:`normalized_edit_distance` — character-level Levenshtein distance,
  normalized to ``0..1`` by the longer string. Sensitive to fine wording
  changes; the default kind.
* :func:`token_set_jaccard_distance` — ``1 - Jaccard`` over whitespace tokens.
  Coarser; robust to reordering and to tokenizer-level jitter.

The thresholding contract:

* Run the baseline K times. The pairwise deltas among those baseline outputs
  define a **noise floor** (:func:`noise_floor`) — the largest movement the
  endpoint produces *with no intervention at all*.
* An ablated row's delta is only ``changed`` if it sits comfortably above that
  floor. Below the floor → ``unchanged`` (inert). A pathological/empty output →
  ``degenerate`` (unresolved, never falsely reported inert).

:func:`classify_delta` returns a :class:`DeltaResult` carrying the score, the
verdict, and a ``0..1`` confidence band (how far above the floor the delta sits,
scaled by the floor's own spread). :func:`multi_sample_verdict` folds several
ablated samples into one robust verdict so a single noisy re-run cannot flip an
inert row to causal.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from statistics import mean, pstdev
from typing import Sequence

# ---------------------------------------------------------------------------
# Delta primitives (pure, no I/O)
# ---------------------------------------------------------------------------


def _levenshtein(a: str, b: str) -> int:
    """Classic O(len(a)*len(b)) edit distance with a one-row rolling buffer."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        current = [i]
        for j, cb in enumerate(b, start=1):
            insert = previous[j] + 1
            delete = current[j - 1] + 1
            substitute = previous[j - 1] + (ca != cb)
            current.append(min(insert, delete, substitute))
        previous = current
    return previous[-1]


def normalized_edit_distance(a: str, b: str) -> float:
    """Levenshtein distance normalized to ``0..1`` by the longer string.

    ``0.0`` = identical, ``1.0`` = maximally different for the given lengths.
    """
    if not a and not b:
        return 0.0
    longest = max(len(a), len(b))
    return _levenshtein(a, b) / longest if longest else 0.0


def token_set_jaccard_distance(a: str, b: str) -> float:
    """``1 - Jaccard`` similarity over whitespace-split token *sets*.

    Coarser than edit distance and order-insensitive; useful as a secondary
    signal that survives tokenizer-level jitter.
    """
    sa, sb = set(a.split()), set(b.split())
    if not sa and not sb:
        return 0.0
    union = sa | sb
    if not union:
        return 0.0
    return 1.0 - len(sa & sb) / len(union)


#: Marker the replay client renders into ``ChatResult.text`` for each emitted
#: tool call (``tool_call:<name>``), so a tool-call delta can be computed from
#: the (string) outputs the ablation engine already compares. See
#: :func:`tool_call_diff_distance` and :meth:`ReplayClient._parse`.
TOOL_CALL_MARKER = "tool_call"


def _tool_call_names(text: str) -> list[str]:
    """Extract the ordered tool-call names a model emitted (``tool_call:<name>``).

    The capture class ``[A-Za-z0-9_.\\-]+`` keeps hyphenated and dotted tool
    names (e.g. ``read-file``, ``write.file``) intact. ``\\w+`` truncated at the
    first ``-``/``.``, so ``read-file`` captured as ``read`` and two different
    tools (``read-file`` vs ``read-dir``) collided into a false-inert (the
    exact misclassification the ledger exists to prevent). Hyphens/dots are
    common in non-OpenAI endpoints LedgerMem explicitly targets
    (DeepSeek/Qwen/Kimi/GLM, Claude Code/Codex proxies).
    """
    return re.findall(rf"{TOOL_CALL_MARKER}:([A-Za-z0-9_.\-]+)", text)


def _seq_edit_distance(x: Sequence[str], y: Sequence[str]) -> int:
    """Levenshtein over two equal-token-editable sequences (lists of strings)."""
    if x == y:
        return 0
    if not x:
        return len(y)
    if not y:
        return len(x)
    previous = list(range(len(y) + 1))
    for i, cx in enumerate(x, start=1):
        current = [i]
        for j, cy in enumerate(y, start=1):
            insert = previous[j] + 1
            delete = current[j - 1] + 1
            substitute = previous[j - 1] + (cx != cy)
            current.append(min(insert, delete, substitute))
        previous = current
    return previous[-1]


def _extract_logprob_floats(carrier: object) -> list[float]:
    """Pull the per-token logprob floats from a logprob carrier.

    A carrier is the parsed ``choices[0].logprobs.content`` list surfaced on
    :attr:`ledgermem.replay_client.ChatResult.logprobs`: a list of dicts each
    carrying a numeric ``logprob`` (and ``token``). A list of bare floats is
    also accepted for direct unit-testing. Returns ``[]`` for anything else
    (incl. plain strings — a token-logprob delta cannot be read off text).
    """
    if not isinstance(carrier, (list, tuple)) or not carrier:
        return []
    out: list[float] = []
    for entry in carrier:
        if isinstance(entry, dict):
            value = entry.get("logprob")
            if value is not None:
                out.append(float(value))
        elif isinstance(entry, (int, float)):
            out.append(float(entry))
    return out


def token_logprob_distance(a: object, b: object) -> float:
    """The ``token_logprob`` delta between a baseline and an ablated completion.

    Real when called with **logprob carriers** — the parsed
    ``choices[0].logprobs.content`` lists that
    :meth:`ledgermem.replay_client.ReplayClient._parse` surfaces on
    :attr:`ChatResult.logprobs` when the caller requested ``logprobs=True``
    (which :func:`ledgermem.ablation.ablate_turn` does when
    ``kind == "token_logprob"``). A positive delta means the ablated
    completion was *less* confident on its own tokens, so the held-out row
    plausibly mattered: the delta is the mean per-token logprob drop,
    squashed to ``0..1`` via ``1 - exp(-drop)`` so it slots into the same
    confidence-band thresholding (:func:`classify_delta` / :func:`noise_floor`)
    as the string deltas. An ablated run that became *more* confident (drop
    <= 0) reads as ``0.0`` (inert); one side producing logprobs and the other
    not reads as ``1.0`` (maximally different).

    Called with plain *strings* (no logprob carrier) it raises a clear
    message: a token-logprob delta cannot be computed from text alone. The
    real path never hits this — the ablation engine passes carriers — but a
    direct caller passing strings gets the actionable hint instead of a
    silent ``0.0`` that would mislabel every row inert.
    """
    if isinstance(a, str) or isinstance(b, str):
        raise ValueError(
            "token_logprob delta requires logprobs in the replay response; "
            "request logprobs=True on the replay client or use "
            "edit_distance/token_set_jaccard/tool_call_diff"
        )
    la = _extract_logprob_floats(a)
    lb = _extract_logprob_floats(b)
    if not la and not lb:
        return 0.0
    if not la or not lb:
        # One completion produced logprobs and the other did not -> maximally
        # different (e.g. a tool-call-only reply with no content logprobs).
        return 1.0
    drop = mean(la) - mean(lb)  # >0 when the ablated run is less confident
    if drop <= 0:
        return 0.0
    return 1.0 - math.exp(-drop)


def tool_call_diff_distance(a: str, b: str) -> float:
    """Normalized edit distance over the *tool-call name sequences*.

    When the replay response carries tool calls, :meth:`ReplayClient._parse`
    renders each as ``tool_call:<name>`` into ``ChatResult.text`` (so the
    string-delta path still runs). This metric compares the ordered
    tool-call *names* — two turns that call the same tools in a different
    order, or drop a tool call, register as a real delta while remaining
    robust to the wording around them.
    """
    na, nb = _tool_call_names(a), _tool_call_names(b)
    if not na and not nb:
        return 0.0
    longest = max(len(na), len(nb))
    if not longest:
        return 0.0
    return _seq_edit_distance(na, nb) / longest


#: Registry so callers can select a metric by ``delta_kind``-adjacent name.
#: Every kind in :data:`ledgermem.store.DELTA_KINDS` is present here, so a
#: ``delta_kind`` the store accepts can actually be computed (``token_logprob``
#: raises a clear "needs logprobs" message rather than crashing as unknown).
DELTA_METRICS = {
    "edit_distance": normalized_edit_distance,
    "token_set_jaccard": token_set_jaccard_distance,
    "tool_call_diff": tool_call_diff_distance,
    "token_logprob": token_logprob_distance,
}


def compute_delta(a: str, b: str, kind: str = "edit_distance") -> float:
    """Compute a normalized ``0..1`` delta between two outputs by *kind*."""
    try:
        metric = DELTA_METRICS[kind]
    except KeyError as exc:
        raise ValueError(
            f"unknown metric {kind!r}; expected one of {sorted(DELTA_METRICS)}"
        ) from exc
    return metric(a, b)


# ---------------------------------------------------------------------------
# Noise floor + verdicts
# ---------------------------------------------------------------------------

#: Verdicts, aligned with ``store.DELTA_VERDICTS``.
VERDICT_CHANGED = "changed"
VERDICT_UNCHANGED = "unchanged"
VERDICT_DEGENERATE = "degenerate"

#: Multiplier on the baseline spread that a delta must clear to count as real.
DEFAULT_SIGMA = 3.0

#: Absolute floor so that with perfectly deterministic baselines (spread 0) a
#: trivial delta still does not read as influence.
DEFAULT_MIN_FLOOR = 0.02


@dataclass(slots=True)
class NoiseFloor:
    """Baseline-vs-baseline movement statistics for one turn.

    ``value`` is the threshold an ablated delta must clear; it combines the
    observed mean+spread of baseline pairwise deltas (scaled by ``sigma``) with
    an absolute minimum floor.
    """

    mean: float
    spread: float
    value: float
    samples: int


def _pairwise_deltas(outputs: Sequence[str], kind: str) -> list[float]:
    deltas: list[float] = []
    for i in range(len(outputs)):
        for j in range(i + 1, len(outputs)):
            a, b = outputs[i], outputs[j]
            if kind == "token_logprob":
                # The noise floor must be invariant to the order the baseline
                # samples happen to be indexed in. ``token_logprob_distance`` is
                # intentionally DIRECTIONAL for the ablation delta
                # (``drop = mean(la) - mean(lb)``, returning 0.0 when the ablated
                # run is *more* confident = inert), but reusing that directional
                # function for baseline-vs-baseline pairs collapses the floor
                # whenever the lower-indexed sample is the less-confident one —
                # same data, a ~6x-different threshold, purely from indexing.
                # Symmetrize ONLY the floor's pairwise delta
                # (``max(d(a,b), d(b,a))`` == ``1 - exp(-abs(mean(la)-mean(lb)))``);
                # the ablation delta itself stays directional via
                # ``classify_delta``/``compute_delta``. The string kinds are
                # symmetric already and are unaffected.
                deltas.append(
                    max(
                        token_logprob_distance(a, b),
                        token_logprob_distance(b, a),
                    )
                )
            else:
                deltas.append(compute_delta(a, b, kind))
    return deltas


def noise_floor(
    baseline_outputs: Sequence[str],
    *,
    kind: str = "edit_distance",
    sigma: float = DEFAULT_SIGMA,
    min_floor: float = DEFAULT_MIN_FLOOR,
) -> NoiseFloor:
    """Derive the decoding-noise floor from repeated baseline replays.

    Pass K baseline outputs (K >= 2 recommended). With fewer than two samples
    the floor collapses to ``min_floor`` — we cannot estimate spread, so we stay
    conservative. The returned ``value`` is::

        max(min_floor, mean_pairwise_delta + sigma * spread)
    """
    deltas = _pairwise_deltas(baseline_outputs, kind)
    if not deltas:
        return NoiseFloor(mean=0.0, spread=0.0, value=min_floor, samples=len(baseline_outputs))
    m = mean(deltas)
    s = pstdev(deltas) if len(deltas) > 1 else 0.0
    value = max(min_floor, m + sigma * s)
    return NoiseFloor(mean=m, spread=s, value=value, samples=len(baseline_outputs))


@dataclass(slots=True)
class DeltaResult:
    """One ablated row's classified influence."""

    delta_score: float
    verdict: str
    confidence: float
    floor: float
    kind: str


def _is_degenerate(ablated_output: object) -> bool:
    """A blank/whitespace-only (or empty carrier) ablated output is unresolved.

    String deltas (``edit_distance`` / ``token_set_jaccard`` /
    ``tool_call_diff``) pass the assistant ``text``: a whitespace-only reply
    is degenerate. The ``token_logprob`` delta passes the parsed logprob
    *carrier* (a list of per-token dicts): an empty list (no content
    logprobs) is degenerate. Never raises on a non-string carrier.
    """
    if isinstance(ablated_output, str):
        return not ablated_output.strip()
    # A logprob carrier (list) is degenerate when empty; other falsy carriers
    # (None) are degenerate too.
    return not ablated_output


def classify_delta(
    baseline_output: str,
    ablated_output: str,
    floor: NoiseFloor | float,
    *,
    kind: str = "edit_distance",
) -> DeltaResult:
    """Classify a single ablated output against the baseline and noise floor.

    ``floor`` may be a :class:`NoiseFloor` (preferred — its spread feeds the
    confidence band) or a bare float threshold.

    Confidence is a ``0..1`` band: how far the delta sits above the floor,
    scaled by the floor's spread (so a large movement over a *tight* baseline is
    more confident than the same movement over a jittery one).

    A comparison that cannot discriminate — a degenerate baseline, or a floor at
    the metric's ``1.0`` maximum — is ``degenerate`` (unresolved), never
    ``unchanged``: "inert" is a claim the measurement has to earn.

    For the ``token_logprob`` kind the "outputs" are the parsed logprob
    carriers (lists), not strings; see :func:`token_logprob_distance`.
    """
    floor_value = floor.value if isinstance(floor, NoiseFloor) else float(floor)
    spread = floor.spread if isinstance(floor, NoiseFloor) else 0.0

    # The baseline is what every verdict is measured against. When it is itself
    # degenerate (a blank reply, or an empty logprob carrier), the comparison
    # cannot discriminate: an identical blank ablated reply scores 0.0 and would
    # read ``unchanged``, certifying every row inert on the strength of a
    # baseline that answered nothing. Report unresolved instead.
    if _is_degenerate(baseline_output):
        return DeltaResult(
            delta_score=1.0,
            verdict=VERDICT_DEGENERATE,
            confidence=0.0,
            floor=floor_value,
            kind=kind,
        )

    # Every delta metric is normalized to 0..1, so a noise floor at (or past)
    # that maximum can never be cleared by ANY ablated delta: a jittery baseline
    # whose replays already differ by the whole range would otherwise mark every
    # row inert — the false all-inert ledger this tool exists to prevent.
    # ``noise_floor`` derives ``mean + sigma * spread`` unbounded, so this is
    # reachable at the default --baseline-samples 3 against a non-deterministic
    # endpoint. Such a turn is unmeasurable: unresolved, never inert.
    if floor_value >= 1.0:
        return DeltaResult(
            delta_score=compute_delta(baseline_output, ablated_output, kind),
            verdict=VERDICT_DEGENERATE,
            confidence=0.0,
            floor=floor_value,
            kind=kind,
        )

    if _is_degenerate(ablated_output):
        return DeltaResult(
            delta_score=1.0,
            verdict=VERDICT_DEGENERATE,
            confidence=0.0,
            floor=floor_value,
            kind=kind,
        )

    score = compute_delta(baseline_output, ablated_output, kind)
    if score > floor_value:
        margin = score - floor_value
        # Scale confidence by the noise spread so a large movement over a
        # *tight* baseline is more confident than the same movement over a
        # jittery one. When the baseline was perfectly deterministic
        # (spread == 0 — the advertised temperature-0 / fixed-seed replay), use
        # an absolute reference scale of 1.0 so confidence = 1 - exp(-margin)
        # increases monotonically with how far above the floor the delta sits.
        # The previous ``max(margin, 1e-6)`` collapsed to ``margin`` for any
        # margin > 1e-6, making margin/scale == 1 and confidence == 1-exp(-1)
        # ~= 0.632 for EVERY changed row regardless of magnitude — defeating
        # the "how far above the floor" intent in exactly the default config.
        scale = spread if spread > 0 else 1.0
        confidence = 1.0 - math.exp(-margin / scale)
        verdict = VERDICT_CHANGED
    else:
        confidence = 0.0
        verdict = VERDICT_UNCHANGED

    return DeltaResult(
        delta_score=score,
        verdict=verdict,
        confidence=max(0.0, min(1.0, confidence)),
        floor=floor_value,
        kind=kind,
    )


def multi_sample_verdict(
    baseline_output: str,
    ablated_outputs: Sequence[str],
    floor: NoiseFloor | float,
    *,
    kind: str = "edit_distance",
    changed_fraction: float = 0.5,
) -> DeltaResult:
    """Fold several ablated re-runs of the same row into one robust verdict.

    Decoding is noisy, so one re-run can spuriously move (or spuriously not
    move) the output. Running the ablation R times and requiring at least
    ``changed_fraction`` of samples to clear the floor keeps a single noisy
    sample from flipping an inert row to ``changed``.

    The reported ``delta_score`` is the median-like mean of per-sample scores;
    the confidence is the mean confidence of the ``changed`` samples (or 0 when
    the row is judged unchanged). If every sample is degenerate the verdict is
    ``degenerate``.
    """
    if not ablated_outputs:
        raise ValueError("multi_sample_verdict needs at least one ablated output")

    results = [
        classify_delta(baseline_output, out, floor, kind=kind)
        for out in ablated_outputs
    ]
    if all(r.verdict == VERDICT_DEGENERATE for r in results):
        return DeltaResult(
            delta_score=1.0,
            verdict=VERDICT_DEGENERATE,
            confidence=0.0,
            floor=results[0].floor,
            kind=kind,
        )

    resolved = [r for r in results if r.verdict != VERDICT_DEGENERATE]
    changed = [r for r in resolved if r.verdict == VERDICT_CHANGED]
    mean_score = mean(r.delta_score for r in resolved)
    fraction_changed = len(changed) / len(resolved)

    if fraction_changed >= changed_fraction:
        verdict = VERDICT_CHANGED
        confidence = mean(r.confidence for r in changed) if changed else 0.0
    else:
        verdict = VERDICT_UNCHANGED
        confidence = 0.0

    return DeltaResult(
        delta_score=mean_score,
        verdict=verdict,
        confidence=max(0.0, min(1.0, confidence)),
        floor=resolved[0].floor,
        kind=kind,
    )
