"""Write to and read from the Supabase database over its REST API (PostgREST).

Only the cloud jobs use this, with the service key (SUPABASE_SERVICE_KEY), which
bypasses row-level security. The dashboard never sees that key: it signs in and
reads with the public anon key.

    db = Supabase.from_env()
    run_id = db.start_run("live", data_cutoff, model_version="v2")
    db.upsert("projections", rows, on_conflict="run_id,game_id,market,outcome,player_id,point,bookmaker")
    db.finish_run(run_id, "ok")
"""

from __future__ import annotations

import datetime as dt
import json
import math
from typing import Any, Iterable

import numpy as np
import pandas as pd
import requests

from nba_model import config

CHUNK = 500          # rows per request; keeps each body well under PostgREST limits
TIMEOUT = 60


class SupabaseError(RuntimeError):
    pass


def clean(value: Any) -> Any:
    """Make one value JSON-safe: NaN and NaT become null, numpy and dates become plain types."""
    if value is None or value is pd.NaT or value is pd.NA:
        return None
    if isinstance(value, (float, np.floating)):
        if math.isnan(value):
            return None
        # a whole number goes out as one: integer columns refuse "117.0", numeric ones take 117
        return int(value) if float(value).is_integer() else float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, (dt.datetime, dt.date)):
        return value.isoformat()
    return value


def records(rows: pd.DataFrame | Iterable[dict]) -> list[dict]:
    if isinstance(rows, pd.DataFrame):
        rows = rows.to_dict(orient="records")
    return [{k: clean(v) for k, v in r.items()} for r in rows]


class Supabase:
    def __init__(self, url: str, key: str, session: requests.Session | None = None):
        self.base = url.rstrip("/") + "/rest/v1"
        self.http = session or requests.Session()
        self.http.headers.update({"apikey": key, "Authorization": f"Bearer {key}",
                                  "Content-Type": "application/json"})

    @classmethod
    def from_env(cls) -> "Supabase":
        return cls(config.secret("SUPABASE_URL"), config.secret("SUPABASE_SERVICE_KEY"))

    def _call(self, method: str, table: str, *, params=None, body=None, prefer: str | None = None):
        headers = {"Prefer": prefer} if prefer else {}
        r = self.http.request(method, f"{self.base}/{table}", params=params, headers=headers,
                              data=None if body is None else json.dumps(body), timeout=TIMEOUT)
        if r.status_code >= 300:
            # the body names the column or constraint at fault; never includes the key
            raise SupabaseError(f"{method} {table}: HTTP {r.status_code}: {r.text[:500]}")
        return r.json() if r.content and r.headers.get("content-type", "").startswith("application/json") else None

    def upsert(self, table: str, rows, on_conflict: str | None = None, ignore_duplicates: bool = False) -> int:
        """Insert rows, updating any that already exist on the on_conflict columns. Returns the count sent."""
        data = records(rows)
        res = "ignore-duplicates" if ignore_duplicates else "merge-duplicates"
        params = {"on_conflict": on_conflict} if on_conflict else None
        for i in range(0, len(data), CHUNK):
            self._call("POST", table, params=params, body=data[i:i + CHUNK],
                       prefer=f"resolution={res},return=minimal")
        return len(data)

    def insert(self, table: str, rows) -> list[dict]:
        """Insert and return the stored rows (with generated ids)."""
        out = []
        data = records(rows)
        for i in range(0, len(data), CHUNK):
            out += self._call("POST", table, body=data[i:i + CHUNK], prefer="return=representation") or []
        return out

    def update(self, table: str, values: dict, **eq) -> None:
        params = {k: f"eq.{clean(v)}" for k, v in eq.items()}
        if not params:
            raise ValueError("update needs at least one filter")
        self._call("PATCH", table, params=params, body={k: clean(v) for k, v in values.items()},
                   prefer="return=minimal")

    def delete(self, table: str, **filters) -> None:
        """Delete rows matching PostgREST filters, e.g. game_id='in.(a,b)'. Refuses an empty filter."""
        if not filters:
            raise ValueError("delete needs at least one filter")
        self._call("DELETE", table, params=filters, prefer="return=minimal")

    def select(self, table: str, columns: str = "*", **filters) -> list[dict]:
        """Read every matching row (pages of 1000). Filters are PostgREST strings, e.g. game_date='gte.2026-10-20'."""
        out, start = [], 0
        while True:
            params = {"select": columns, **filters}
            r = self.http.get(f"{self.base}/{table}", params=params, timeout=TIMEOUT,
                              headers={"Range-Unit": "items", "Range": f"{start}-{start + 999}"})
            if r.status_code >= 300:
                raise SupabaseError(f"GET {table}: HTTP {r.status_code}: {r.text[:500]}")
            page = r.json()
            out += page
            if len(page) < 1000:
                return out
            start += 1000

    # ---- model runs ----
    def start_run(self, kind: str, data_cutoff, model_version: str, code_version: str | None = None,
                  params: dict | None = None) -> int:
        row = self.insert("model_runs", [{"run_kind": kind, "data_cutoff": data_cutoff, "model_version": model_version,
                                          "code_version": code_version, "params": params or {}}])
        return int(row[0]["run_id"])

    def finish_run(self, run_id: int, status: str, notes: str | None = None) -> None:
        self.update("model_runs", {"status": status, "finished_at": dt.datetime.now(dt.timezone.utc),
                                   "notes": notes}, run_id=run_id)


PROJECTION_KEY = "run_id,game_id,market,outcome,player_id,point,bookmaker"
PLAY_KEY = "game_id,market,outcome,player_id,point,bookmaker"
