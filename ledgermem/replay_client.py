"""Deterministic OpenAI-compatible chat client for replay ablation.

The whole causal claim in LedgerMem rests on *reproducible* replay: to attribute
an output delta to a removed memory row (rather than to sampling noise), the
baseline and the ablated re-runs must be as close to deterministic as the
endpoint allows. This client therefore defaults to ``temperature = 0`` and a
fixed ``seed``, and POSTs to any OpenAI-compatible ``/v1/chat/completions``
endpoint — so it works against OpenAI, and equally against DeepSeek / Qwen /
Kimi / GLM and local runners (Claude Code / Codex proxies) that expose the same
wire format.

Configuration precedence (highest first):
    1. explicit :class:`ReplayConfig` fields
    2. environment variables (``LEDGERMEM_BASE_URL`` / ``_API_KEY`` / ``_MODEL``)

Only :mod:`httpx` is used for transport; nothing here is OpenAI-SDK specific.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

import httpx

DEFAULT_BASE_URL = "https://api.openai.com/v1"
DEFAULT_MODEL = "gpt-4o-mini"
DEFAULT_SEED = 42
DEFAULT_TEMPERATURE = 0.0
DEFAULT_TIMEOUT = 60.0

# Env var names (documented so users can wire any OpenAI-compatible endpoint).
ENV_BASE_URL = "LEDGERMEM_BASE_URL"
ENV_API_KEY = "LEDGERMEM_API_KEY"
ENV_MODEL = "LEDGERMEM_MODEL"


class ReplayError(RuntimeError):
    """Raised when the endpoint returns a non-2xx status or malformed body."""


@dataclass(slots=True)
class ReplayConfig:
    """Endpoint + decoding parameters for a deterministic replay.

    ``base_url`` should point at the API root (``.../v1``); the client appends
    ``/chat/completions``. Leaving a field ``None`` falls back to the matching
    environment variable, then to the module default.
    """

    base_url: str | None = None
    api_key: str | None = None
    model: str | None = None
    seed: int = DEFAULT_SEED
    temperature: float = DEFAULT_TEMPERATURE
    timeout: float = DEFAULT_TIMEOUT
    extra_headers: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_env(cls, **overrides: Any) -> "ReplayConfig":
        """Build a config from environment variables, applying any overrides."""
        cfg = cls(
            base_url=os.getenv(ENV_BASE_URL),
            api_key=os.getenv(ENV_API_KEY),
            model=os.getenv(ENV_MODEL),
        )
        for key, value in overrides.items():
            if value is not None:
                setattr(cfg, key, value)
        return cfg

    # -- resolved values (defaults applied) ---------------------------------

    @property
    def resolved_base_url(self) -> str:
        base = self.base_url or os.getenv(ENV_BASE_URL) or DEFAULT_BASE_URL
        return base.rstrip("/")

    @property
    def resolved_model(self) -> str:
        return self.model or os.getenv(ENV_MODEL) or DEFAULT_MODEL

    @property
    def resolved_api_key(self) -> str | None:
        return self.api_key or os.getenv(ENV_API_KEY)

    def to_endpoint_dict(self) -> dict[str, Any]:
        """Serializable, secret-free view for :mod:`ledgermem.store` persistence.

        The API key is deliberately excluded — the ledger records *how* a turn
        was replayed (endpoint, model, seed, temperature) without ever storing
        the credential.
        """
        return {
            "base_url": self.resolved_base_url,
            "model": self.resolved_model,
            "seed": self.seed,
            "temperature": self.temperature,
        }


@dataclass(slots=True)
class ChatResult:
    """The assistant reply plus token usage for one completion.

    ``tool_calls`` carries the parsed ``message.tool_calls`` array so a future
    ``token_logprob``/structured-delta path can use it; when ``content`` is
    absent the names are rendered into ``text`` as ``tool_call:<name>`` so the
    string-delta metrics (incl. ``tool_call_diff``) still run instead of
    reading the turn as a degenerate blank.

    ``logprobs`` carries the parsed ``choices[0].logprobs.content`` list (one
    entry per generated token, each with ``token`` / ``logprob`` / optional
    ``top_logprobs``). It is populated only when the caller requested
    ``logprobs=True`` (see :meth:`ReplayClient.complete`); the
    ``token_logprob`` delta kind reads it off :class:`ChatResult` rather than
    off ``text``, so a real per-token confidence delta can be computed.
    """

    text: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    model: str
    finish_reason: str | None
    raw: dict[str, Any]
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    logprobs: list[dict[str, Any]] = field(default_factory=list)


class ReplayClient:
    """A minimal, deterministic chat client over an OpenAI-compatible endpoint.

    Reuses one :class:`httpx.Client` across calls (leave-one-out ablation issues
    N+1 completions per turn, so connection reuse matters). Close it explicitly
    or use it as a context manager::

        with ReplayClient(ReplayConfig.from_env()) as client:
            result = client.complete(messages)
    """

    def __init__(
        self,
        config: ReplayConfig | None = None,
        *,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.config = config or ReplayConfig.from_env()
        self._client = http_client or httpx.Client(timeout=self.config.timeout)
        self._owns_client = http_client is None

    # -- lifecycle ----------------------------------------------------------

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> "ReplayClient":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- request ------------------------------------------------------------

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        api_key = self.config.resolved_api_key
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        headers.update(self.config.extra_headers)
        return headers

    def _payload(
        self, messages: list[dict[str, str]], **overrides: Any
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.config.resolved_model,
            "messages": messages,
            "temperature": self.config.temperature,
            "seed": self.config.seed,
        }
        # Callers may pin max_tokens / top_p etc. for even tighter determinism,
        # or request logprobs=True (+ top_logprobs) so the token_logprob delta
        # kind can read per-token logprobs off the response.
        payload.update({k: v for k, v in overrides.items() if v is not None})
        return payload

    def complete(
        self, messages: list[dict[str, str]], **overrides: Any
    ) -> ChatResult:
        """POST one chat completion and return the assistant text + usage.

        *messages* is the standard OpenAI ``[{role, content}, ...]`` list.
        Extra keyword arguments (e.g. ``max_tokens``, ``top_p``,
        ``logprobs=True``, ``top_logprobs=N``) are merged into the request
        body, so a caller can further constrain decoding or request logprobs
        for the ``token_logprob`` delta kind.

        Raises :class:`ReplayError` on transport failure, non-2xx status, or a
        response body that is missing ``choices``.
        """
        url = f"{self.config.resolved_base_url}/chat/completions"
        try:
            response = self._client.post(
                url,
                headers=self._headers(),
                json=self._payload(messages, **overrides),
            )
        except httpx.HTTPError as exc:  # network / timeout / DNS
            raise ReplayError(f"replay request to {url} failed: {exc}") from exc

        if response.status_code >= 400:
            raise ReplayError(
                f"endpoint {url} returned {response.status_code}: "
                f"{response.text[:500]}"
            )

        try:
            data = response.json()
        except ValueError as exc:
            raise ReplayError(
                f"endpoint {url} returned non-JSON body: {response.text[:200]}"
            ) from exc

        return self._parse(data)

    @staticmethod
    def _parse(data: dict[str, Any]) -> ChatResult:
        # Defense in depth: a 200 with a JSON body whose fields are null /
        # malformed (``usage: {"prompt_tokens": null}``, ``choices: [null]``,
        # a top-level ``null`` body — common for the non-OpenAI deployments
        # LedgerMem targets: DeepSeek/Qwen/Kimi/GLM, vLLM/proxy configs) makes
        # the field access below raise raw TypeError/AttributeError, which are
        # NOT subclasses of ValueError and so escape ``run_replay``'s
        # ``except (ReplayError, ValueError)`` as an uncaught traceback — the
        # same broken-error-path class the v0.4.0 fix-replay-error-uncaught-
        # traceback closed (but only for ReplayError). Wrap the parse so a
        # malformed-but-JSON response raises a clean ReplayError (caught by
        # run_replay and surfaced as a one-line ClickException); the explicit
        # "no choices" guard below stays the first check and passes through
        # unchanged (ReplayError is not in the caught tuple).
        try:
            choices = data.get("choices")
            if not choices:
                raise ReplayError(f"response has no choices: {data!r}")
            choice = choices[0]
            message = choice.get("message") or {}
            text = message.get("content")
            tool_calls = list(message.get("tool_calls") or [])
            if not text:
                # Some endpoints return content=None OR content="" (empty string,
                # not null) for reasoning-only / tool-call-only replies — a shape
                # several non-OpenAI proxies / vLLM-style servers LedgerMem targets
                # (DeepSeek/Qwen/Kimi/GLM, Claude Code/Codex proxies) emit. Treating
                # an empty string the same as null here renders the tool_call:<name>
                # markers into `text` whenever content is absent OR empty; otherwise
                # `content=""` + tool_calls would leave `text` blank and
                # tool_call_diff would return 0.0 for both runs (a false inert).
                # When there are tool calls, render each as `tool_call:<name>` so
                # the delta metrics (incl. tool_call_diff) still run; otherwise fall
                # back to an empty string via "\n".join([]) so a genuinely-empty
                # reply still reads as degenerate, not as a false inert.
                from ledgermem.metrics import TOOL_CALL_MARKER

                rendered = []
                for tc in tool_calls:
                    fn = tc.get("function") if isinstance(tc, dict) else None
                    name = (fn or {}).get("name") or ""
                    if name:
                        rendered.append(f"{TOOL_CALL_MARKER}:{name}")
                text = "\n".join(rendered)
            # Surface per-token logprobs when the caller asked for them
            # (logprobs=True [+ top_logprobs]); the token_logprob delta kind reads
            # these off ChatResult instead of off `text`. Absent -> empty list.
            logprobs_obj = choice.get("logprobs") or {}
            logprob_content = list(logprobs_obj.get("content") or [])
            usage = data.get("usage") or {}
            return ChatResult(
                text=text,
                prompt_tokens=int(usage.get("prompt_tokens", 0)),
                completion_tokens=int(usage.get("completion_tokens", 0)),
                total_tokens=int(usage.get("total_tokens", 0)),
                model=data.get("model", ""),
                finish_reason=choice.get("finish_reason"),
                raw=data,
                tool_calls=tool_calls,
                logprobs=logprob_content,
            )
        except (TypeError, AttributeError, KeyError, ValueError) as exc:
            raise ReplayError(
                f"malformed replay response — could not parse a null/missing "
                f"usage, choices, or body field ({exc.__class__.__name__}: {exc}); "
                f"response={data!r}"
            ) from exc
