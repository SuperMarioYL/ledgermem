#!/usr/bin/env python3
"""A tiny offline OpenAI-compatible /chat/completions server for the demo.

The vhs demo (docs/demo.tape) must run without a live LLM, so this stdlib-only
server stands in for one. It is deterministic and *content-aware*: it returns a
"rate limiter" answer only when the injected memory block still contains the
two rows that actually matter for the sample turn (the slowapi rate-limit
convention and the /login endpoint map). Hold either of those out and the
answer degrades — which is exactly the causal signal LedgerMem's leave-one-out
ablation measures, so the demo prints a real, non-trivial shock number.

Usage (started by the tape, killed by the tape when done)::

    python docs/mock_endpoint.py 8919 &
    LEDGERMEM_BASE_URL=http://127.0.0.1:8919/v1 ledgermem replay ...

This file is a demo/test fixture, not part of the shipped package.
"""

from __future__ import annotations

import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# Markers whose presence in the injected memory block makes the "good" answer
# possible. Both must survive for the endpoint to emit the full rate-limited
# handler; dropping either flips the output (a causal row).
RATE_LIMIT_MARKER = "slowapi"
LOGIN_MARKER = "/login endpoint"

_GOOD = (
    "Add `@limiter.limit(\"5/minute\")` above the /login handler in "
    "api/server.py, importing the slowapi Limiter from api/limits.py to match "
    "the project's existing rate-limiting convention."
)
_NO_RATE = (
    "I added input validation to the /login handler in api/server.py, but I "
    "could not find the project's rate-limiting convention, so no limiter was "
    "applied."
)
_NO_LOGIN = (
    "Add `@limiter.limit(\"5/minute\")` using the slowapi Limiter, but I could "
    "not locate the target endpoint in the codebase, so please confirm the file."
)


def _answer_for(messages: list[dict]) -> str:
    memory = "\n".join(
        m.get("content", "") for m in messages if m.get("role") == "system"
    )
    has_rate = RATE_LIMIT_MARKER in memory
    has_login = LOGIN_MARKER in memory
    if has_rate and has_login:
        return _GOOD
    if not has_rate:
        return _NO_RATE
    return _NO_LOGIN


class Handler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:  # noqa: N802 (stdlib naming)
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length) if length else b"{}"
        try:
            payload = json.loads(body or b"{}")
        except ValueError:
            payload = {}
        text = _answer_for(payload.get("messages", []))
        response = {
            "id": "chatcmpl-demo",
            "object": "chat.completion",
            "model": payload.get("model", "mock-model"),
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 0,
                "completion_tokens": len(text.split()),
                "total_tokens": len(text.split()),
            },
        }
        data = json.dumps(response).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args: object) -> None:  # silence request logging
        pass


def main() -> None:
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8919
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
