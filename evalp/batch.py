"""Message Batches path for large offline runs of a Claude target (50% cheaper).

Flow: ``evalp batch submit`` builds one request per item (same params as the live
:class:`ClaudeTarget`) -> wait (usually < 1 h, max 24 h) -> ``evalp batch collect``
writes each result into the *result cache* under the same
(dataset hash, target config hash, item id) key the runner uses. A normal
``evalp run`` afterwards is then served entirely from cache, so grading,
statistics, storage and reports need no batch-specific code.

Batches reject the ``fallbacks`` parameter, so refused items stay refusals here
(recorded as such) instead of being retried on a fallback model.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel

from evalp.claude_common import first_text, read_usage, refusal_category
from evalp.datasets import Dataset
from evalp.domain import TargetResponse
from evalp.runner import target_cache_key
from evalp.storage.base import RunStore
from evalp.targets.base import config_hash
from evalp.targets.claude import ClaudeTarget, build_request


class BatchManifest(BaseModel):
    batch_id: str
    dataset_hash: str
    target_config_hash: str
    custom_ids: dict[str, str]  # custom_id -> item id (custom ids must match ^[a-zA-Z0-9_-]{1,64}$)


def build_batch_requests(
    target: ClaudeTarget, dataset: Dataset, split: str | None
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    requests: list[dict[str, Any]] = []
    ids: dict[str, str] = {}
    assert target.prompt is not None
    for n, item in enumerate(dataset.split(split)):
        custom_id = f"item-{n:06d}"
        ids[custom_id] = item.id
        params = build_request(
            model=target.config()["model"],
            effort=target.effort,
            max_tokens=target.max_tokens,
            prompt=target.prompt,
            item=item,
        )
        requests.append({"custom_id": custom_id, "params": params})
    return requests, ids


async def submit_batch(client: Any, target: ClaudeTarget, dataset: Dataset, split: str | None) -> BatchManifest:
    requests, ids = build_batch_requests(target, dataset, split)
    batch = await client.messages.batches.create(requests=requests)
    return BatchManifest(
        batch_id=batch.id, dataset_hash=dataset.content_hash, target_config_hash=config_hash(target), custom_ids=ids
    )


async def batch_status(client: Any, batch_id: str) -> str:
    batch = await client.messages.batches.retrieve(batch_id)
    return str(batch.processing_status)


async def collect_batch(client: Any, manifest: BatchManifest, store: RunStore) -> dict[str, float]:
    """Write succeeded/refused results into the result cache. Errored or expired
    requests are left uncached so the next live run retries them. Batch spend is
    returned here (runs served from cache report zero target cost)."""
    counts: dict[str, float] = {"cached": 0, "refusal": 0, "errored": 0, "cost_usd": 0.0}
    results = await client.messages.batches.results(manifest.batch_id)
    async for res in results:  # results arrive in any order: key by custom_id
        item_id = manifest.custom_ids.get(res.custom_id)
        if item_id is None:
            continue
        if res.result.type != "succeeded":
            counts["errored"] += 1
            continue
        msg = res.result.message
        usage = read_usage(msg)
        common: dict[str, Any] = {
            "model": msg.model,
            "input_tokens": usage.input_tokens,
            "output_tokens": usage.output_tokens,
            "cache_read_tokens": usage.cache_read_tokens,
            "cache_write_tokens": usage.cache_write_tokens,
            "cost_usd": usage.cost(msg.model, batch=True),
        }
        if msg.stop_reason == "refusal":
            resp = TargetResponse(outcome="refusal", raw={"refusal_category": refusal_category(msg), "batch": True}, **common)
            counts["refusal"] += 1
        else:
            resp = TargetResponse(text=first_text(msg), raw={"stop_reason": msg.stop_reason, "batch": True}, **common)
            counts["cached"] += 1
        counts["cost_usd"] += resp.cost_usd
        key = target_cache_key(manifest.dataset_hash, manifest.target_config_hash, item_id)
        await store.cache_put(key, resp.model_dump(mode="json"))
    return counts
