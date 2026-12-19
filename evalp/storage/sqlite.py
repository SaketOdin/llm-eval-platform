"""SQLite store (default). Zero-ops, single file, good for a laptop or one CI job.

sqlite3 is synchronous, so calls run in a worker thread behind a lock; WAL mode
lets the API read run history while a run is writing.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import threading
from pathlib import Path
from typing import Any

from evalp.domain import ItemResult, PromptVersion, RunRecord, utcnow

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id     TEXT PRIMARY KEY,
    suite      TEXT NOT NULL,
    status     TEXT NOT NULL,
    started_at TEXT NOT NULL,
    data       TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS runs_suite_started ON runs (suite, started_at DESC);
CREATE TABLE IF NOT EXISTS item_results (
    run_id  TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    item_id TEXT NOT NULL,
    data    TEXT NOT NULL,
    PRIMARY KEY (run_id, item_id)
);
CREATE TABLE IF NOT EXISTS result_cache (
    key        TEXT PRIMARY KEY,
    value      TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS prompts (
    name       TEXT NOT NULL,
    version    TEXT NOT NULL,
    sha256     TEXT NOT NULL,
    template   TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (name, version, sha256)
);
CREATE TABLE IF NOT EXISTS baselines (
    suite  TEXT PRIMARY KEY,
    run_id TEXT NOT NULL
);
"""


class SqliteStore:
    def __init__(self, path: str) -> None:
        self.path = path
        self._conn: sqlite3.Connection | None = None
        self._lock = threading.Lock()

    def _connect(self) -> sqlite3.Connection:
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.path, check_same_thread=False)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        conn.executescript(SCHEMA)
        return conn

    async def _run(self, sql: str, params: tuple[Any, ...] = (), *, fetch: bool = False) -> list[tuple[Any, ...]]:
        def work() -> list[tuple[Any, ...]]:
            with self._lock:
                if self._conn is None:
                    self._conn = self._connect()
                cur = self._conn.execute(sql, params)
                rows = cur.fetchall() if fetch else []
                self._conn.commit()
                return rows

        return await asyncio.to_thread(work)

    async def start(self) -> None:
        await self._run("SELECT 1")

    async def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None

    async def ping(self) -> bool:
        try:
            await self._run("SELECT 1", fetch=True)
            return True
        except sqlite3.Error:
            return False

    async def save_run(self, run: RunRecord) -> None:
        await self._run(
            # Upsert, not INSERT OR REPLACE: REPLACE deletes the row first, which
            # would cascade-delete every item result of the run.
            "INSERT INTO runs (run_id, suite, status, started_at, data) VALUES (?, ?, ?, ?, ?) "
            "ON CONFLICT (run_id) DO UPDATE SET status = excluded.status, data = excluded.data",
            (run.run_id, run.suite, run.status, run.started_at.isoformat(), run.model_dump_json()),
        )

    async def save_item(self, result: ItemResult) -> None:
        await self._run(
            "INSERT OR REPLACE INTO item_results (run_id, item_id, data) VALUES (?, ?, ?)",
            (result.run_id, result.item_id, result.model_dump_json()),
        )

    async def get_run(self, run_id: str) -> RunRecord | None:
        rows = await self._run("SELECT data FROM runs WHERE run_id = ?", (run_id,), fetch=True)
        return RunRecord.model_validate_json(rows[0][0]) if rows else None

    async def list_runs(self, suite: str | None = None, limit: int = 50) -> list[RunRecord]:
        if suite is None:
            rows = await self._run("SELECT data FROM runs ORDER BY started_at DESC LIMIT ?", (limit,), fetch=True)
        else:
            rows = await self._run(
                "SELECT data FROM runs WHERE suite = ? ORDER BY started_at DESC LIMIT ?", (suite, limit), fetch=True
            )
        return [RunRecord.model_validate_json(r[0]) for r in rows]

    async def get_items(self, run_id: str) -> list[ItemResult]:
        rows = await self._run(
            "SELECT data FROM item_results WHERE run_id = ? ORDER BY item_id", (run_id,), fetch=True
        )
        return [ItemResult.model_validate_json(r[0]) for r in rows]

    async def cache_get(self, key: str) -> dict[str, Any] | None:
        rows = await self._run("SELECT value FROM result_cache WHERE key = ?", (key,), fetch=True)
        if not rows:
            return None
        value: dict[str, Any] = json.loads(rows[0][0])
        return value

    async def cache_put(self, key: str, value: dict[str, Any]) -> None:
        await self._run(
            "INSERT OR REPLACE INTO result_cache (key, value, created_at) VALUES (?, ?, ?)",
            (key, json.dumps(value), utcnow().isoformat()),
        )

    async def save_prompt(self, prompt: PromptVersion) -> None:
        await self._run(
            "INSERT OR IGNORE INTO prompts (name, version, sha256, template, created_at) VALUES (?, ?, ?, ?, ?)",
            (prompt.name, prompt.version, prompt.sha256, prompt.template, utcnow().isoformat()),
        )

    async def list_prompts(self, name: str | None = None) -> list[PromptVersion]:
        sql = "SELECT name, version, template, sha256 FROM prompts"
        params: tuple[Any, ...] = ()
        if name is not None:
            sql += " WHERE name = ?"
            params = (name,)
        rows = await self._run(sql + " ORDER BY name, version, created_at", params, fetch=True)
        return [PromptVersion(name=r[0], version=r[1], template=r[2], sha256=r[3]) for r in rows]

    async def set_baseline(self, suite: str, run_id: str) -> None:
        await self._run("INSERT OR REPLACE INTO baselines (suite, run_id) VALUES (?, ?)", (suite, run_id))

    async def get_baseline(self, suite: str) -> str | None:
        rows = await self._run("SELECT run_id FROM baselines WHERE suite = ?", (suite,), fetch=True)
        return str(rows[0][0]) if rows else None
