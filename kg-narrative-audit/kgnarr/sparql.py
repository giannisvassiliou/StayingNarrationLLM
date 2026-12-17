"""Minimal SPARQL client: POST (GET fallback), retries with backoff, on-disk result cache.

The cache matters for reproducibility: every query result is stored, so a seed that
worked once keeps working when the public endpoint is slow or down.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import requests

# Wikimedia asks for a descriptive User-Agent; set KGN_USER_AGENT to add your contact details.
USER_AGENT = os.environ.get(
    "KGN_USER_AGENT",
    "kg-narrative-audit/1.0",
)
# 405/403 from DBpedia's nginx are usually temporary blocking, so they are retried too.
RETRYABLE = {403, 405, 429, 500, 502, 503, 504}
_local = threading.local()
# Wikimedia allows only a few parallel queries per client; more gives HTTP 429.
_CONCURRENCY = int(os.environ.get("KGN_SPARQL_CONCURRENCY", "4"))
_gates: dict[str, threading.BoundedSemaphore] = {}
_gates_lock = threading.Lock()


def _gate(endpoint: str) -> threading.BoundedSemaphore:
    with _gates_lock:
        if endpoint not in _gates:
            _gates[endpoint] = threading.BoundedSemaphore(_CONCURRENCY)
        return _gates[endpoint]


@contextmanager
def fast_lookups(timeout: int, retries: int = 1):
    """Within this block (in this thread), queries use a short timeout and few retries."""
    old = getattr(_local, "limits", None)
    _local.limits = (timeout, retries)
    try:
        yield
    finally:
        _local.limits = old


class SparqlError(RuntimeError):
    pass


class _RateLimited(Exception):
    def __init__(self, wait: float):
        super().__init__(f"rate limited, retry after {wait}s")
        self.wait = wait


class _Permanent(SparqlError):
    """An answer that retrying will not fix (e.g. 400 or a non-JSON body)."""


class Sparql:
    def __init__(self, endpoint: str, cache_dir: Path, timeout: int = 60, retries: int = 4,
                 send_format: bool = True):
        self.endpoint = endpoint
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.timeout = timeout
        self.retries = retries
        self.send_format = send_format

    def _request(self, query: str, method: str):
        data = {"query": query}
        if self.send_format:
            data["format"] = "application/sparql-results+json"
        timeout = (getattr(_local, "limits", None) or (self.timeout, None))[0]
        headers = {"Accept": "application/sparql-results+json", "User-Agent": USER_AGENT}
        if method == "POST":
            resp = requests.post(self.endpoint, data=data, timeout=timeout, headers=headers)
        else:
            resp = requests.get(self.endpoint, params=data, timeout=timeout, headers=headers)
        snippet = " ".join(resp.text[:300].split())
        if resp.status_code == 429:
            try:
                wait = float(resp.headers.get("Retry-After", "5"))
            except ValueError:
                wait = 5.0
            raise _RateLimited(min(max(wait, 1.0), 60.0))
        if resp.status_code in RETRYABLE:
            raise SparqlError(f"HTTP {resp.status_code} ({method}) from {self.endpoint}: {snippet}")
        if resp.status_code >= 400:
            raise _Permanent(f"HTTP {resp.status_code} ({method}) from {self.endpoint}: {snippet}")
        try:
            data = resp.json()
        except ValueError:
            ctype = resp.headers.get("Content-Type", "unknown")
            raise _Permanent(f"{self.endpoint} answered with {ctype}, not JSON: {snippet or '(empty body)'}")
        try:
            return data["boolean"] if "boolean" in data else data["results"]["bindings"]
        except (KeyError, TypeError):
            raise _Permanent(f"{self.endpoint} returned JSON without SPARQL results: {snippet}")

    def _run(self, query: str):
        key = hashlib.sha1((self.endpoint + "\n" + query).encode("utf-8")).hexdigest()
        path = self.cache_dir / f"{key}.json"
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))

        last: Exception | None = None
        retries = (getattr(_local, "limits", None) or (None, self.retries))[1]
        method = "POST"
        rate_waits = 0
        attempt = 0
        while attempt < retries:
            try:
                with _gate(self.endpoint):
                    result = self._request(query, method)
                path.write_text(json.dumps(result), encoding="utf-8")
                return result
            except _Permanent:
                raise
            except _RateLimited as exc:
                # rate limiting is not a failure of the query: wait as asked, without using up retries
                last = SparqlError(f"HTTP 429 from {self.endpoint}")
                rate_waits += 1
                if rate_waits > 6:
                    break
                time.sleep(exc.wait)
                continue
            except (requests.RequestException, SparqlError) as exc:
                last = exc
                if "405" in str(exc) or "403" in str(exc):
                    method = "GET" if method == "POST" else "POST"  # alternate methods
                if attempt < retries - 1:
                    time.sleep(3 * (2 ** attempt))
                attempt += 1
        raise SparqlError(f"no answer after {retries} attempt(s): {last}")

    def select(self, query: str) -> list[dict]:
        return self._run(query)

    def ask(self, query: str) -> bool:
        return bool(self._run(query))
