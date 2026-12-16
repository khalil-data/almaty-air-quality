"""One HTTP session with retries, backoff, rate-limit handling and an on-disk cache."""

from __future__ import annotations

import hashlib
import time
from collections.abc import Callable, Mapping
from pathlib import Path

import requests

RETRY_STATUS = {429, 500, 502, 503, 504}


def cache_key(url: str, params: Mapping[str, object] | None = None) -> str:
    items = sorted((params or {}).items())
    raw = url + "?" + "&".join(f"{k}={v}" for k, v in items)
    return hashlib.sha256(raw.encode()).hexdigest()[:32]


def backoff_seconds(attempt: int, retry_after: str | None, base: float = 1.0) -> float:
    """Honour the server's Retry-After when it sends one, else back off exponentially."""
    if retry_after:
        try:
            return max(float(retry_after), 0.0)
        except ValueError:
            pass
    return base * 2**attempt


class Http:
    def __init__(
        self,
        cache_dir: Path | None = None,
        headers: Mapping[str, str] | None = None,
        max_retries: int = 5,
        min_interval: float = 0.0,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": "airq/1.0"})
        if headers:
            self.session.headers.update(headers)
        self.cache_dir = cache_dir
        self.max_retries = max_retries
        self.min_interval = min_interval
        self._sleep = sleep
        self._last_call = 0.0

    def _throttle(self) -> None:
        wait = self.min_interval - (time.monotonic() - self._last_call)
        if wait > 0:
            self._sleep(wait)
        self._last_call = time.monotonic()

    def forget(self, url: str, params: Mapping[str, object] | None = None) -> None:
        """Drop a cached response, for when it turned out to be an error page."""
        if self.cache_dir is not None:
            (self.cache_dir / cache_key(url, params)).unlink(missing_ok=True)

    def get_bytes(
        self,
        url: str,
        params: Mapping[str, object] | None = None,
        cache: bool = True,
        not_found_ok: bool = False,
    ) -> bytes | None:
        path = self.cache_dir / cache_key(url, params) if self.cache_dir else None
        if cache and path is not None and path.exists():
            return path.read_bytes()

        for attempt in range(self.max_retries + 1):
            self._throttle()
            try:
                resp = self.session.get(url, params=params, timeout=60)
            except (requests.ConnectionError, requests.Timeout):
                if attempt == self.max_retries:
                    raise
                self._sleep(backoff_seconds(attempt, None))
                continue
            if resp.status_code == 404 and not_found_ok:
                return None
            if resp.status_code in RETRY_STATUS and attempt < self.max_retries:
                reset = resp.headers.get("Retry-After") or resp.headers.get("x-ratelimit-reset")
                self._sleep(backoff_seconds(attempt, reset))
                continue
            resp.raise_for_status()
            if cache and path is not None:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(resp.content)
            return resp.content
        raise RuntimeError(f"gave up on {url}")
