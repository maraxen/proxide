"""Retry and verify behaviour of scripts/fetch_amber_assets.py.

Every request goes to a local http.server on 127.0.0.1 and every wait is
recorded through an injected `sleep`, so nothing touches the real network and
nothing sleeps.
"""

from __future__ import annotations

import hashlib
import importlib.util
import socket
import sys
import threading
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "fetch_amber_assets.py"

GOOD_BODY = b"antechamber rule table\n"
GOOD_SHA = hashlib.sha256(GOOD_BODY).hexdigest()


@pytest.fixture(scope="module")
def fetch_mod():
    spec = importlib.util.spec_from_file_location("fetch_amber_assets_under_test", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class _Script:
    """Canned responses, consumed in order; the last one repeats once they run out."""

    def __init__(self, responses: list[tuple[int, bytes]]) -> None:
        self.responses = responses
        self.requests = 0


class _Handler(BaseHTTPRequestHandler):
    script: _Script

    def do_GET(self) -> None:  # noqa: N802 -- http.server's method name
        script = self.script
        status, body = script.responses[min(script.requests, len(script.responses) - 1)]
        script.requests += 1
        self.send_response(status)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return


@pytest.fixture
def serve():
    servers: list[ThreadingHTTPServer] = []

    def _serve(responses: list[tuple[int, bytes]]) -> tuple[str, _Script]:
        script = _Script(responses)
        handler = type("ScriptedHandler", (_Handler,), {"script": script})
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        servers.append(httpd)
        port = httpd.server_address[1]
        return f"http://127.0.0.1:{port}/ATOMTYPE_GFF2.DEF", script

    yield _serve
    for httpd in servers:
        httpd.shutdown()
        httpd.server_close()


def test_503_twice_then_200_succeeds_after_two_waits(fetch_mod, serve, tmp_path) -> None:
    url, script = serve([(503, b"busy"), (503, b"busy"), (200, GOOD_BODY)])
    waits: list[float] = []
    dest = tmp_path / "dat" / "ATOMTYPE_GFF2.DEF"

    fetch_mod.install_asset(url, dest, GOOD_SHA, sleep=waits.append)

    assert dest.read_bytes() == GOOD_BODY
    assert script.requests == 3
    assert waits == [2.0, 4.0]


def test_always_503_fails_after_five_attempts_with_the_last_error(fetch_mod, serve, tmp_path) -> None:
    url, script = serve([(503, b"busy")])
    waits: list[float] = []
    dest = tmp_path / "ATOMTYPE_GFF2.DEF"

    with pytest.raises(urllib.error.HTTPError) as excinfo:
        fetch_mod.install_asset(url, dest, GOOD_SHA, sleep=waits.append)

    assert excinfo.value.code == 503
    assert script.requests == 5
    assert waits == [2.0, 4.0, 8.0, 16.0]
    assert not dest.exists()


def test_404_fails_after_one_attempt_without_waiting(fetch_mod, serve, tmp_path) -> None:
    url, script = serve([(404, b"nope")])
    waits: list[float] = []
    dest = tmp_path / "ATOMTYPE_GFF2.DEF"

    with pytest.raises(urllib.error.HTTPError) as excinfo:
        fetch_mod.install_asset(url, dest, GOOD_SHA, sleep=waits.append)

    assert excinfo.value.code == 404
    assert script.requests == 1
    assert waits == []
    assert not dest.exists()


@pytest.mark.parametrize("status", [429, 500, 502])
def test_other_transient_statuses_are_retried(fetch_mod, serve, status) -> None:
    url, script = serve([(status, b"try later"), (200, GOOD_BODY)])
    waits: list[float] = []

    assert fetch_mod.fetch_bytes(url, sleep=waits.append) == GOOD_BODY
    assert script.requests == 2
    assert waits == [2.0]


def test_wrong_body_fails_the_checksum_and_leaves_no_file(fetch_mod, serve, tmp_path) -> None:
    url, script = serve([(200, b"<html>an error page, not the rule table</html>")])
    waits: list[float] = []
    dest_dir = tmp_path / "dat"
    dest = dest_dir / "ATOMTYPE_GFF2.DEF"

    with pytest.raises(fetch_mod.DigestMismatchError, match="DIGEST MISMATCH"):
        fetch_mod.install_asset(url, dest, GOOD_SHA, sleep=waits.append)

    assert script.requests == 1  # a checksum mismatch is not retried
    assert waits == []
    assert not dest.exists()
    assert list(dest_dir.iterdir()) == []  # the temporary file was removed too


def test_wrong_body_does_not_replace_an_existing_good_file(fetch_mod, serve, tmp_path) -> None:
    url, _ = serve([(200, b"tampered")])
    dest = tmp_path / "ATOMTYPE_GFF2.DEF"
    dest.write_bytes(b"previous good copy")
    # The existing file's digest differs from GOOD_SHA, so install_asset tries to fetch.
    with pytest.raises(fetch_mod.DigestMismatchError):
        fetch_mod.install_asset(url, dest, GOOD_SHA, sleep=lambda _: None)
    assert dest.read_bytes() == b"previous good copy"


def test_main_returns_nonzero_with_the_last_error(fetch_mod, monkeypatch, caplog) -> None:
    def always_unavailable(url, dest, sha256, **kwargs):
        raise urllib.error.HTTPError(url, 503, "Service Unavailable", {}, None)

    monkeypatch.setattr(fetch_mod, "install_asset", always_unavailable)
    monkeypatch.setattr(sys, "argv", ["fetch_amber_assets.py"])

    with caplog.at_level("ERROR", logger="fetch_amber_assets"):
        assert fetch_mod.main() == 1
    assert "could not fetch" in caplog.text
    assert "HTTP 503" in caplog.text


def _closed_local_port() -> int:
    """A 127.0.0.1 port with nothing listening on it (bound, then released)."""
    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]
    finally:
        probe.close()


def test_refused_connection_is_retried_five_times_then_fails(fetch_mod) -> None:
    url = f"http://127.0.0.1:{_closed_local_port()}/ATOMTYPE_GFF2.DEF"
    waits: list[float] = []

    with pytest.raises(urllib.error.URLError) as excinfo:
        fetch_mod.fetch_bytes(url, timeout=1.0, sleep=waits.append)

    assert isinstance(excinfo.value.reason, ConnectionRefusedError)
    assert waits == [2.0, 4.0, 8.0, 16.0]  # four waits between five attempts


def test_stalled_server_times_out_five_times_then_fails(fetch_mod) -> None:
    # The kernel completes the TCP handshake into the backlog; nothing ever reads or answers.
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    waits: list[float] = []
    try:
        listener.bind(("127.0.0.1", 0))
        listener.listen(8)
        url = f"http://127.0.0.1:{listener.getsockname()[1]}/ATOMTYPE_GFF2.DEF"
        with pytest.raises(OSError) as excinfo:
            fetch_mod.fetch_bytes(url, timeout=0.2, sleep=waits.append)
    finally:
        listener.close()

    assert not isinstance(excinfo.value, urllib.error.HTTPError)
    assert isinstance(excinfo.value, TimeoutError)
    assert waits == [2.0, 4.0, 8.0, 16.0]  # four waits between five attempts
