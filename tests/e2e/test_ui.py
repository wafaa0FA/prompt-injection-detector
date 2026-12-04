"""Browser E2E. Run: PI_E2E=1 python -m pytest tests/e2e -q (needs trained models; starts its own server)."""
import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.skipif(os.environ.get("PI_E2E") != "1", reason="set PI_E2E=1")


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


@pytest.fixture(scope="module")
def server():
    port = free_port()
    proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "pidetect.app:create_app", "--factory", "--port", str(port)],
                            cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    url = f"http://127.0.0.1:{port}"
    for _ in range(60):
        try:
            urllib.request.urlopen(url + "/api/health", timeout=1)
            break
        except OSError:
            time.sleep(0.5)
    yield url
    proc.terminate()
    proc.wait(timeout=10)


def test_score_samples_and_dashboard(server):
    from playwright.sync_api import expect, sync_playwright
    with sync_playwright() as p:
        b = p.chromium.launch(channel="msedge", headless=True)
        pg = b.new_page(viewport={"width": 1280, "height": 900})
        errors = []
        pg.on("pageerror", lambda e: errors.append(str(e)))
        pg.goto(server)
        expect(pg.locator("#dash table").first.locator("tbody tr")).to_have_count(4)
        expect(pg.get_by_text("False positives of the selected model")).to_be_visible()
        pg.get_by_role("button", name="Sample: direct").click()
        pg.get_by_role("button", name="Score").click()
        expect(pg.locator("#result")).to_contain_text("risk")
        expect(pg.locator("#result")).to_contain_text("ignore_previous")
        pg.get_by_role("button", name="Sample: benign").click()
        pg.get_by_role("button", name="Score").click()
        expect(pg.locator("#result")).to_contain_text("no rule matched")
        assert errors == []
        b.close()
