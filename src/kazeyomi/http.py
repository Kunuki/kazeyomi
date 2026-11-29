"""Shared HTTP client: per-host token-bucket limiter, disk cache, retries.

Every network call in the project goes through `get` / `post_json` so that
rate limits and caching are enforced in one place.
"""
from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from . import config

log = logging.getLogger(__name__)


class RateLimited(Exception):
    """Raised on 429 so tenacity retries after the server-indicated delay."""

    def __init__(self, retry_after: float, host: str = "?"):
        super().__init__(f"rate limited by {host}, retry after {retry_after:.0f}s")
        self.retry_after = retry_after
        self.host = host


class TransientError(Exception):
    pass


class _TokenBucket:
    """Steady-rate limiter safe under thread contention (next-free-slot scheduling)."""

    def __init__(self, rate: float, burst: int):
        self.interval = 1.0 / rate
        self.next_free = time.monotonic()
        self.lock = threading.Lock()

    def acquire(self) -> None:
        with self.lock:
            now = time.monotonic()
            self.next_free = max(self.next_free, now)
            wait = self.next_free - now
            self.next_free += self.interval
        if wait > 0:
            time.sleep(wait)

    def penalize(self, seconds: float) -> None:
        """Shared cooldown after a 429: every thread waits for this host, not just the one that tripped it."""
        with self.lock:
            self.next_free = max(self.next_free, time.monotonic() + seconds)


_buckets: dict[str, _TokenBucket] = {}
_buckets_lock = threading.Lock()


def _bucket(host: str) -> _TokenBucket:
    with _buckets_lock:
        if host not in _buckets:
            lim = config.HOST_LIMITS.get(host, config.DEFAULT_LIMIT)
            _buckets[host] = _TokenBucket(lim.rate_per_sec, lim.burst)
        return _buckets[host]


@dataclass
class CachedResponse:
    status: int
    text: str
    from_cache: bool
    url: str

    def json(self) -> Any:
        return json.loads(self.text)


def _cache_path(source: str, key: str, ext: str) -> Path:
    h = hashlib.sha1(key.encode()).hexdigest()
    return config.RAW_DIR / source / h[:2] / f"{h}.{ext}"


def _read_cache(path: Path) -> str | None:
    if path.exists():
        return path.read_text(encoding="utf-8")
    return None


def _write_cache(path: Path, text: str, meta: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    path.with_suffix(path.suffix + ".meta.json").write_text(json.dumps(meta), encoding="utf-8")


_client: httpx.Client | None = None
_client_lock = threading.Lock()


def client() -> httpx.Client:
    global _client
    with _client_lock:
        if _client is None:
            _client = httpx.Client(
                headers={"User-Agent": config.USER_AGENT, "Accept": "*/*"},
                timeout=httpx.Timeout(30.0, connect=15.0),
                follow_redirects=True,
                http2=False,
                # Recycle idle keep-alive connections: a day-long pool to one CDN edge went silent (MAL, 2026-10-26).
                limits=httpx.Limits(max_keepalive_connections=8, keepalive_expiry=20.0),
            )
        return _client


def _raise_for(resp: httpx.Response) -> None:
    if resp.status_code == 429:
        ra = resp.headers.get("Retry-After")
        try:
            delay = float(ra) if ra else 60.0
        except ValueError:
            delay = 60.0
        host = urlparse(str(resp.request.url)).netloc
        _bucket(host).penalize(delay)
        raise RateLimited(delay, host)
    if resp.status_code >= 500:
        raise TransientError(f"{resp.status_code} for {resp.request.url}")


def _wait_rate_limited(retry_state):  # tenacity hook
    exc = retry_state.outcome.exception()
    if isinstance(exc, RateLimited):
        log.warning("429 from %s; sleeping %.0fs", exc.host, exc.retry_after)
        return min(exc.retry_after + 1, 120)
    wait = wait_exponential(multiplier=2, min=2, max=60)(retry_state)
    url = retry_state.args[1] if len(retry_state.args) > 1 else "?"
    log.warning("retry %d for %s after %s: %s; sleeping %.0fs", retry_state.attempt_number, url, type(exc).__name__, str(exc)[:120], wait)
    return wait


@retry(
    retry=retry_if_exception_type((RateLimited, TransientError, httpx.TransportError)),
    stop=stop_after_attempt(6),
    wait=_wait_rate_limited,
    reraise=True,
)
def _do_request(method: str, url: str, **kw) -> httpx.Response:
    host = urlparse(url).netloc
    _bucket(host).acquire()
    resp = client().request(method, url, **kw)
    _raise_for(resp)
    return resp


def get(
    url: str,
    *,
    source: str,
    params: dict[str, Any] | None = None,
    cache: bool = True,
    ext: str = "json",
    ok_statuses: tuple[int, ...] = (200,),
    cache_404: bool = True,
) -> CachedResponse:
    """GET with caching. 404s are cached as empty text with status 404."""
    key = url + ("?" + json.dumps(params, sort_keys=True) if params else "")
    path = _cache_path(source, key, ext)
    if cache:
        cached = _read_cache(path)
        if cached is not None:
            meta_p = path.with_suffix(path.suffix + ".meta.json")
            status = 200
            if meta_p.exists():
                status = json.loads(meta_p.read_text()).get("status", 200)
            return CachedResponse(status=status, text=cached, from_cache=True, url=url)
    resp = _do_request("GET", url, params=params)
    if resp.status_code not in ok_statuses and not (resp.status_code == 404 and cache_404):
        raise httpx.HTTPStatusError(f"{resp.status_code} for {url}: {resp.text[:300]}", request=resp.request, response=resp)
    text = resp.text if resp.status_code != 404 else ""
    if cache:
        _write_cache(path, text, {"status": resp.status_code, "url": str(resp.url), "fetched_at": time.time()})
    return CachedResponse(status=resp.status_code, text=text, from_cache=False, url=str(resp.url))


def post_json(url: str, *, source: str, body: dict[str, Any], cache: bool = True) -> CachedResponse:
    key = url + "#" + json.dumps(body, sort_keys=True)
    path = _cache_path(source, key, "json")
    if cache:
        cached = _read_cache(path)
        if cached is not None:
            return CachedResponse(status=200, text=cached, from_cache=True, url=url)
    resp = _do_request("POST", url, json=body, headers={"Content-Type": "application/json"})
    if resp.status_code != 200 and not (resp.status_code == 404 and resp.text.lstrip().startswith("{")):
        raise httpx.HTTPStatusError(
            f"{resp.status_code} for {url}: {resp.text[:500]}", request=resp.request, response=resp
        )
    if cache:
        _write_cache(path, resp.text, {"status": resp.status_code, "url": url, "fetched_at": time.time()})
    return CachedResponse(status=resp.status_code, text=resp.text, from_cache=False, url=url)


def download(url: str, dest: Path, *, source: str) -> bool:
    """Download a binary file to dest. Returns True if downloaded or already present."""
    if dest.exists() and dest.stat().st_size > 0:
        return True
    try:
        resp = _do_request("GET", url)
    except Exception as e:  # noqa: BLE001
        log.warning("download failed %s: %s", url, e)
        return False
    if resp.status_code != 200:
        return False
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(resp.content)
    return True


def raw_path_for(source: str, key: str, ext: str = "json") -> str:
    """Public helper so callers can record where a raw response lives."""
    return str(_cache_path(source, key, ext).relative_to(config.PROJECT_ROOT))
