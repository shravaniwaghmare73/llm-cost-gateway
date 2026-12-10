"""SQLite ledger of every request (cost, tokens, latency, route) and the response cache."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS requests (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  ts REAL NOT NULL,
  api_key TEXT NOT NULL,
  route TEXT,
  tier TEXT,
  model TEXT,
  status TEXT NOT NULL,
  input_tokens INTEGER DEFAULT 0,
  output_tokens INTEGER DEFAULT 0,
  thinking_tokens INTEGER DEFAULT 0,
  cost_usd REAL DEFAULT 0,
  latency_ms REAL DEFAULT 0,
  cache_hit INTEGER DEFAULT 0,
  attempts INTEGER DEFAULT 0,
  fallback_from TEXT,
  reason TEXT,
  error TEXT
);
CREATE INDEX IF NOT EXISTS requests_key_ts ON requests (api_key, ts);
CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, ts REAL NOT NULL, value TEXT NOT NULL);
"""


def cache_key(tier_name: str, model: str, params: dict, messages: list[dict]) -> str:
    blob = json.dumps([tier_name, model, params, messages], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode()).hexdigest()


def start_of_utc_day(ts: float) -> float:
    d = datetime.fromtimestamp(ts, tz=timezone.utc)
    return datetime(d.year, d.month, d.day, tzinfo=timezone.utc).timestamp()


class Store:
    def __init__(self, path: str | Path = ":memory:", clock=time.time):
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.executescript(SCHEMA)
        self.lock = threading.Lock()
        self.clock = clock

    def log(self, **row) -> None:
        row.setdefault("ts", self.clock())
        cols = ",".join(row)
        with self.lock:
            self.db.execute(f"INSERT INTO requests ({cols}) VALUES ({','.join('?' * len(row))})", list(row.values()))
            self.db.commit()

    def spend_today(self, api_key: str) -> float:
        since = start_of_utc_day(self.clock())
        with self.lock:
            (v,) = self.db.execute("SELECT COALESCE(SUM(cost_usd),0) FROM requests WHERE api_key=? AND ts>=?", (api_key, since)).fetchone()
        return float(v)

    def cache_get(self, key: str, ttl_s: float) -> dict | None:
        with self.lock:
            row = self.db.execute("SELECT ts, value FROM cache WHERE key=?", (key,)).fetchone()
        if not row or self.clock() - row[0] > ttl_s:
            return None
        return json.loads(row[1])

    def cache_put(self, key: str, value: dict) -> None:
        with self.lock:
            self.db.execute("INSERT OR REPLACE INTO cache VALUES (?,?,?)", (key, self.clock(), json.dumps(value)))
            self.db.commit()

    def usage(self, api_key: str | None = None) -> dict:
        where, args = ("WHERE api_key=?", (api_key,)) if api_key else ("", ())
        with self.lock:
            rows = self.db.execute(
                f"""SELECT tier, status, COUNT(*), SUM(cache_hit), SUM(input_tokens), SUM(output_tokens), SUM(thinking_tokens),
                           SUM(cost_usd), AVG(latency_ms) FROM requests {where} GROUP BY tier, status ORDER BY tier, status""",
                args,
            ).fetchall()
        out = [
            {"tier": t, "status": s, "requests": n, "cache_hits": ch or 0, "input_tokens": i or 0, "output_tokens": o or 0,
             "thinking_tokens": th or 0, "cost_usd": round(c or 0, 6), "mean_latency_ms": round(lat or 0, 1)}
            for t, s, n, ch, i, o, th, c, lat in rows
        ]  # fmt: skip
        summary = {"requests": sum(r["requests"] for r in out), "cost_usd": round(sum(r["cost_usd"] for r in out), 6), "by_tier": out}
        if api_key:
            summary["api_key"], summary["spent_today_usd"] = api_key, round(self.spend_today(api_key), 6)
        return summary
