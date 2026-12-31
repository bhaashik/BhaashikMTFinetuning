"""Check a synthetic dashboard in Chromium with network requests blocked."""

import json
import os
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

folder = Path(sys.argv[1])
data = json.loads((folder / "analysis.json").read_text())
with sync_playwright() as pw:
    browser = pw.chromium.launch(executable_path=os.environ.get("BHAASHIK_CHROMIUM"))
    tab = browser.new_page()
    tab.route("**/*", lambda route: route.abort())
    tab.set_default_timeout(10000)
    tab.set_content((folder / "index.html").read_text())
    assert tab.inner_text("#position") == "1 of 2"
    tab.fill("#search", "no-match-xyz-123")
    assert "No matches" in tab.inner_text("#position")
    tab.click("#reset")
    tab.click("#next")
    assert tab.inner_text("#position") == "2 of 2"
    assert tab.inner_text("#edits").strip()
    tab.fill("#reviewer", "Synthetic")
    for field in ["#adequacy", "#fluency"]:
        tab.select_option(field, index=2)
    tab.click("#save")
    with tab.expect_download() as dl:
        tab.click("#download")
    review = json.loads(dl.value.path().read_text())
    assert review["analysis_id"] == data["analysis_id"] and len(review["items"]) == 1
    browser.close()
print("Filter, reset, rows, edits and one synthetic review export passed.")
