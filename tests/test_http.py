from airq.http import Http, backoff_seconds


class FakeResponse:
    def __init__(self, status: int, body: bytes = b"", headers: dict | None = None):
        self.status_code = status
        self.content = body
        self.headers = headers or {}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)


def test_backoff_prefers_retry_after():
    assert backoff_seconds(0, "7") == 7
    assert backoff_seconds(3, None) == 8
    assert backoff_seconds(1, "not-a-number") == 2


def test_retries_then_caches(tmp_path, monkeypatch):
    sleeps: list[float] = []
    http = Http(cache_dir=tmp_path, sleep=sleeps.append)
    replies = [FakeResponse(429, headers={"Retry-After": "2"}), FakeResponse(200, b"ok")]
    calls = []

    def fake_get(url, params=None, timeout=None):
        calls.append(url)
        return replies.pop(0)

    monkeypatch.setattr(http.session, "get", fake_get)
    assert http.get_bytes("https://example.test/a") == b"ok"
    assert sleeps == [2.0]
    assert http.get_bytes("https://example.test/a") == b"ok"
    assert len(calls) == 2  # second read came from disk


def test_not_found_can_be_allowed(tmp_path, monkeypatch):
    http = Http(cache_dir=tmp_path)
    monkeypatch.setattr(http.session, "get", lambda *a, **k: FakeResponse(404))
    assert http.get_bytes("https://example.test/missing", not_found_ok=True) is None
