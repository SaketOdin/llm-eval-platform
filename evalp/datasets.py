"""Versioned eval datasets.

A dataset is a JSONL file of :class:`EvalItem` records. Its version is the SHA-256
of the *canonicalised* items (sorted keys, items sorted by id), so reformatting or
reordering the file does not create a new version, but changing any field does.
Runs record this hash, which is what makes "same dataset?" an exact question.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from evalp.domain import EvalItem, canonical_json, sha256_hex


class DatasetError(ValueError):
    pass


@dataclass(frozen=True)
class Dataset:
    name: str
    items: tuple[EvalItem, ...]
    content_hash: str

    @property
    def version(self) -> str:
        return f"{self.name}@{self.content_hash[:12]}"

    def split(self, split: str | None, holdout: float = 0.2) -> list[EvalItem]:
        """Items in ``split``. Items with an explicit ``split`` field keep it; items
        without one are assigned deterministically by hashing their id, so the
        assignment is stable across machines and runs (``holdout`` -> "test")."""
        if split is None or split == "all":
            return list(self.items)
        return [i for i in self.items if assigned_split(i, holdout) == split]

    def split_counts(self, holdout: float = 0.2) -> dict[str, int]:
        return dict(Counter(assigned_split(i, holdout) for i in self.items))


def assigned_split(item: EvalItem, holdout: float = 0.2) -> str:
    if item.split:
        return item.split
    bucket = int(sha256_hex("split", item.id)[:8], 16) / 0xFFFFFFFF
    return "test" if bucket < holdout else "dev"


def hash_items(items: list[EvalItem]) -> str:
    ordered = sorted(items, key=lambda i: i.id)
    return sha256_hex(*(canonical_json(i.model_dump(mode="json")) for i in ordered))


def load_dataset(path: str | Path, name: str | None = None) -> Dataset:
    p = Path(path)
    if not p.exists():
        raise DatasetError(f"dataset not found: {p}")
    items: list[EvalItem] = []
    seen: set[str] = set()
    for lineno, line in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip() or line.lstrip().startswith("//"):
            continue
        try:
            item = EvalItem.model_validate(json.loads(line))
        except Exception as exc:  # json or validation error: point at the line
            raise DatasetError(f"{p}:{lineno}: invalid item: {exc}") from exc
        if item.id in seen:
            raise DatasetError(f"{p}:{lineno}: duplicate item id {item.id!r}")
        seen.add(item.id)
        items.append(item)
    if not items:
        raise DatasetError(f"dataset is empty: {p}")
    return Dataset(name=name or p.stem, items=tuple(items), content_hash=hash_items(items))


def dataset_from_items(name: str, items: list[EvalItem]) -> Dataset:
    return Dataset(name=name, items=tuple(items), content_hash=hash_items(items))
