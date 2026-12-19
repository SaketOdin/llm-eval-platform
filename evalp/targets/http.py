"""HTTP target: POST a JSON payload to any endpoint and extract the answer.

Example (the sibling ``enterprise-rag-platform``)::

    [target]
    type = "http"
    url = "http://localhost:8000/v1/query"
    headers = { "X-API-Key" = "${RAG_API_KEY}" }
    payload = { question = "{{input.question}}", top_k = 5 }
    text_path = "answer"
    retrieved_ids_path = "citations[*].filename"

Header values may reference environment variables as ``${NAME}``; they are
resolved at request time and never stored in the run record or cache key.
"""

from __future__ import annotations

import os
import re
import time
from typing import Any

import httpx

from evalp.domain import EvalItem, PromptVersion, TargetResponse
from evalp.prompts import lookup, render
from evalp.targets.base import TargetError, item_context

_ENV = re.compile(r"\$\{([A-Z0-9_]+)\}")
_SEGMENT = re.compile(r"^([^\[\]]*)((?:\[(?:\*|\d+)\])*)$")
RETRYABLE_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}


class PathError(ValueError):
    pass


def extract(data: Any, path: str) -> Any:
    """Tiny JSONPath subset: ``a.b``, ``a[0].b``, ``a[*].b`` (fan-out)."""
    values: list[Any] = [data]
    fanned = False
    for raw in path.split("."):
        m = _SEGMENT.match(raw)
        if not m:
            raise PathError(f"bad path segment {raw!r}")
        key, indexes = m.group(1), re.findall(r"\[(\*|\d+)\]", m.group(2))
        nxt: list[Any] = []
        for v in values:
            if key:
                if not isinstance(v, dict) or key not in v:
                    raise PathError(f"key {key!r} not found for path {path!r}")
                v = v[key]
            cur = [v]
            for idx in indexes:
                out: list[Any] = []
                for c in cur:
                    if not isinstance(c, list):
                        raise PathError(f"expected a list at {raw!r} for path {path!r}")
                    if idx == "*":
                        out.extend(c)
                        fanned = True
                    else:
                        if int(idx) >= len(c):
                            raise PathError(f"index {idx} out of range for path {path!r}")
                        out.append(c[int(idx)])
                cur = out
            nxt.extend(cur)
        values = nxt
    return values if fanned else values[0]


def render_payload(template: Any, ctx: dict[str, Any]) -> Any:
    if isinstance(template, str):
        # A string that is exactly one placeholder keeps the original type (e.g. int).
        whole = re.fullmatch(r"\{\{\s*([a-zA-Z0-9_.\-]+)\s*\}\}", template)
        if whole:
            return lookup(ctx, whole.group(1))
        return render(template, ctx)
    if isinstance(template, dict):
        return {k: render_payload(v, ctx) for k, v in template.items()}
    if isinstance(template, list):
        return [render_payload(v, ctx) for v in template]
    return template


def resolve_env(value: str) -> str:
    def sub(m: re.Match[str]) -> str:
        name = m.group(1)
        if name not in os.environ:
            raise TargetError(f"environment variable {name} is not set")
        return os.environ[name]

    return _ENV.sub(sub, value)


class HttpTarget:
    type = "http"

    def __init__(
        self,
        *,
        url: str,
        payload: dict[str, Any],
        text_path: str,
        retrieved_ids_path: str | None = None,
        method: str = "POST",
        headers: dict[str, str] | None = None,
        timeout_seconds: float = 60.0,
        model_label: str | None = None,
        prompt: PromptVersion | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.url = url
        self.payload = payload
        self.text_path = text_path
        self.retrieved_ids_path = retrieved_ids_path
        self.method = method.upper()
        self.headers = headers or {}
        self.model: str | None = model_label
        self.prompt = prompt
        self._client = httpx.AsyncClient(timeout=timeout_seconds, transport=transport)

    def config(self) -> dict[str, Any]:
        # Header *names* only: values may hold secrets and must not reach the cache key.
        return {
            "url": self.url,
            "method": self.method,
            "payload": self.payload,
            "text_path": self.text_path,
            "retrieved_ids_path": self.retrieved_ids_path,
            "header_names": sorted(self.headers),
            "model_label": self.model,
        }

    async def invoke(self, item: EvalItem) -> TargetResponse:
        body = render_payload(self.payload, item_context(item))
        headers = {k: resolve_env(v) for k, v in self.headers.items()}
        start = time.perf_counter()
        try:
            resp = await self._client.request(self.method, self.url, json=body, headers=headers)
        except httpx.TimeoutException as exc:
            raise TargetError(f"timeout calling {self.url}", retryable=True) from exc
        except httpx.TransportError as exc:
            raise TargetError(f"transport error calling {self.url}: {exc}", retryable=True) from exc
        latency = (time.perf_counter() - start) * 1000
        if resp.status_code >= 400:
            raise TargetError(
                f"HTTP {resp.status_code} from {self.url}: {resp.text[:200]}",
                retryable=resp.status_code in RETRYABLE_STATUS,
            )
        try:
            data = resp.json()
            text = extract(data, self.text_path)
            retrieved = extract(data, self.retrieved_ids_path) if self.retrieved_ids_path else []
        except (ValueError, PathError) as exc:
            raise TargetError(f"could not parse response from {self.url}: {exc}") from exc
        if not isinstance(retrieved, list):
            retrieved = [retrieved]
        # De-duplicate while keeping rank order (several chunks can cite one document).
        ids = list(dict.fromkeys(str(r) for r in retrieved))
        return TargetResponse(
            text=str(text),
            retrieved_ids=ids,
            model=data.get("model", self.model) if isinstance(data, dict) else self.model,
            latency_ms=latency,
            raw={"status": resp.status_code},
        )

    async def aclose(self) -> None:
        await self._client.aclose()
