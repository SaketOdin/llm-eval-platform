"""Prompt/version registry.

Prompts live in git as ``<prompts_dir>/<name>/<version>.txt`` with a ``### system``
and a ``### user`` section. A reference such as ``rag_answer@v2`` resolves to a
:class:`PromptVersion` carrying the content SHA-256, which every run records - so a
silent edit to "v2" is detectable (same version label, different hash).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from evalp.domain import PromptVersion, sha256_hex

_PLACEHOLDER = re.compile(r"\{\{\s*([a-zA-Z0-9_.\-]+)\s*\}\}")
_SAFE_NAME = re.compile(r"^[A-Za-z0-9_\-]+$")


class PromptError(ValueError):
    pass


@dataclass(frozen=True)
class PromptParts:
    system: str
    user: str


def split_prompt(template: str) -> PromptParts:
    sections: dict[str, list[str]] = {}
    current: str | None = None
    for line in template.splitlines():
        header = line.strip().lower()
        if header in ("### system", "### user"):
            current = header.removeprefix("### ")
            sections[current] = []
        elif current is not None:
            sections[current].append(line)
    if "user" not in sections:
        raise PromptError("prompt must contain a '### user' section")
    return PromptParts(
        system="\n".join(sections.get("system", [])).strip(),
        user="\n".join(sections["user"]).strip(),
    )


def lookup(context: dict[str, Any], dotted: str) -> Any:
    value: Any = context
    for part in dotted.split("."):
        if isinstance(value, dict) and part in value:
            value = value[part]
        else:
            raise PromptError(f"template variable {dotted!r} not found")
    return value


def render(template: str, context: dict[str, Any]) -> str:
    """Replace ``{{a.b}}`` placeholders. Missing variables are an error, not an
    empty string: a silently blank question would produce a meaningless eval."""
    return _PLACEHOLDER.sub(lambda m: str(lookup(context, m.group(1))), template)


class PromptRegistry:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def get(self, ref: str) -> PromptVersion:
        name, sep, version = ref.partition("@")
        if not sep or not _SAFE_NAME.match(name) or not _SAFE_NAME.match(version):
            raise PromptError(f"prompt reference must look like 'name@version', got {ref!r}")
        path = self.root / name / f"{version}.txt"
        if not path.exists():
            raise PromptError(f"prompt not found: {path}")
        template = path.read_text(encoding="utf-8")
        split_prompt(template)  # validate structure early
        return PromptVersion(name=name, version=version, template=template, sha256=sha256_hex(template))

    def versions(self, name: str) -> list[str]:
        if not _SAFE_NAME.match(name):
            raise PromptError(f"invalid prompt name {name!r}")
        return sorted(p.stem for p in (self.root / name).glob("*.txt"))
