from __future__ import annotations

import asyncio
import json
import os
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.config import DATA_DIR, get_settings
from app.serialization import safe_json


def _db_path() -> Path:
    # Resolved per call so tests can redirect via COUNCIL_DB_PATH.
    override = os.environ.get("COUNCIL_DB_PATH")
    return Path(override) if override else DATA_DIR / "council.db"


def _connect() -> sqlite3.Connection:
    path = _db_path()
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    if path.parent == DATA_DIR:
        path.parent.chmod(0o700)
    fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
    os.fchmod(fd, 0o600)
    os.close(fd)
    conn = sqlite3.connect(path, timeout=15.0)
    conn.row_factory = sqlite3.Row
    # WAL lets the history list read while a deliberation is being saved; the
    # busy timeout covers the brief write-lock overlap instead of failing fast.
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=15000")
    return conn


def ensure_schema() -> None:
    with closing(_connect()) as conn, conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS deliberations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                prompt TEXT NOT NULL,
                effort TEXT,
                rounds INTEGER NOT NULL DEFAULT 1,
                seat_count INTEGER NOT NULL DEFAULT 0,
                cost_usd REAL,
                payload TEXT NOT NULL
            )
            """
        )


def _save(result: dict[str, Any], *, effort: str | None, rounds: int) -> dict[str, Any]:
    created_at = datetime.now(UTC).isoformat(timespec="seconds")
    seat_count = len(result.get("replies") or [])
    cost = (result.get("usage_totals") or {}).get("cost_usd")
    with closing(_connect()) as conn, conn:
        cur = conn.execute(
            "INSERT INTO deliberations "
            "(created_at, prompt, effort, rounds, seat_count, cost_usd, payload) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                created_at,
                result.get("prompt", ""),
                effort,
                rounds,
                seat_count,
                cost,
                json.dumps(result, allow_nan=False),
            ),
        )
        new_id = int(cur.lastrowid)
        # Bounded history: full payloads (every round, every seat) are large, so
        # keep the newest N and drop the tail rather than growing forever.
        keep = max(1, get_settings().history_max_rows)
        conn.execute(
            "DELETE FROM deliberations WHERE id NOT IN "
            "(SELECT id FROM deliberations ORDER BY id DESC LIMIT ?)",
            (keep,),
        )
        return {"id": new_id, "created_at": created_at}


_PREVIEW_CHARS = 240


def _history_page(limit: int, offset: int) -> dict[str, Any]:
    with closing(_connect()) as conn, conn:
        # Python's sqlite3 does not implicitly start a transaction for SELECT.
        # Keep the page and its count on one snapshot even under concurrent
        # deletions, inserts and automatic retention.
        conn.execute("BEGIN")
        # substr() on TEXT stops at the first NUL character, so cut the UTF-8
        # bytes instead: 240 characters take at most 960 bytes.
        rows = conn.execute(
            "SELECT id, created_at, substr(CAST(prompt AS BLOB), 1, ?) AS prompt, "
            "effort, rounds, seat_count, cost_usd "
            "FROM deliberations ORDER BY id DESC LIMIT ? OFFSET ?",
            (_PREVIEW_CHARS * 4, limit, offset),
        ).fetchall()
        total = int(conn.execute("SELECT COUNT(*) FROM deliberations").fetchone()[0])
    items = [dict(r) for r in rows]
    for item in items:
        # A character split at the byte limit lies past the preview length.
        # substr() of an empty blob is NULL.
        preview = bytes(item["prompt"] or b"").decode("utf-8", "replace")
        item["prompt"] = preview[:_PREVIEW_CHARS]
        # Older runs could also persist an overflowing estimate in this column.
        item["cost_usd"] = safe_json(item["cost_usd"])
    return {"items": items, "total": total}


def _get(deliberation_id: int) -> dict[str, Any] | None:
    if not 0 < deliberation_id <= 2**63 - 1:
        return None
    with closing(_connect()) as conn:
        row = conn.execute(
            "SELECT created_at, payload FROM deliberations WHERE id = ?",
            (deliberation_id,),
        ).fetchone()
    if not row:
        return None
    # Rows written before result normalization can hold escaped lone
    # surrogates. Repair on read without changing the stored record.
    payload = json.loads(row["payload"])
    data = safe_json(payload)
    totals = payload.get("usage_totals") or {}
    if totals.get("cost_usd") is not None and data["usage_totals"]["cost_usd"] is None:
        data["usage_totals"]["has_unpriced"] = True
    data["id"] = deliberation_id
    data["created_at"] = row["created_at"]
    return data


def _delete(deliberation_id: int) -> bool:
    if not 0 < deliberation_id <= 2**63 - 1:
        return False
    with closing(_connect()) as conn, conn:
        cur = conn.execute("DELETE FROM deliberations WHERE id = ?", (deliberation_id,))
        return cur.rowcount > 0


# Async wrappers — sqlite3 is synchronous, so run off the event loop.
async def save_deliberation(
    result: dict[str, Any], *, effort: str | None, rounds: int
) -> dict[str, Any]:
    return await asyncio.to_thread(_save, result, effort=effort, rounds=rounds)


async def history_page(limit: int = 50, offset: int = 0) -> dict[str, Any]:
    return await asyncio.to_thread(_history_page, limit, offset)


async def get_deliberation(deliberation_id: int) -> dict[str, Any] | None:
    return await asyncio.to_thread(_get, deliberation_id)


async def delete_deliberation(deliberation_id: int) -> bool:
    return await asyncio.to_thread(_delete, deliberation_id)
