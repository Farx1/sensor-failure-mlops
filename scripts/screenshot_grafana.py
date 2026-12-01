"""Save the provisioned Grafana dashboard as docs/grafana-dashboard.png.

Usage: uv run --with playwright python scripts/screenshot_grafana.py [CHROMIUM_EXECUTABLE]
Without an argument Playwright uses its own browser (`playwright install chromium`).
"""

import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

URL = "http://127.0.0.1:30030/d/ai4i-api/ai4i-api?orgId=1&from=now-12m&to=now&kiosk"

with sync_playwright() as p:
    browser = p.chromium.launch(executable_path=sys.argv[1] if len(sys.argv) > 1 else None)
    page = browser.new_page(viewport={"width": 1500, "height": 900})
    page.goto("http://127.0.0.1:30030/login")
    page.fill("input[name=user]", "admin")
    page.fill("input[name=password]", "admin")
    page.keyboard.press("Enter")
    page.wait_for_timeout(4000)  # redirect after login (may show a change-password prompt)
    page.goto(URL)
    page.wait_for_timeout(8000)  # let the panels query Prometheus
    Path("docs").mkdir(exist_ok=True)
    page.screenshot(path="docs/grafana-dashboard.png")
    browser.close()
