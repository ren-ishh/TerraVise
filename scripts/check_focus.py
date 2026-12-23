"""Exercise the mobile crop, model evidence, follow-ups and export on a running server."""

import json
import os
from pathlib import Path
from shutil import which

from playwright.sync_api import expect, sync_playwright

with sync_playwright() as p:
    browser = p.chromium.launch(
        executable_path=os.getenv("CHROMIUM_PATH") or which("chromium")
    )
    page = browser.new_page(
        viewport={"width": 390, "height": 844},
        is_mobile=True,
        has_touch=True,
        reduced_motion="reduce",
    )
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(os.getenv("TERRAVISE_URL", "http://localhost:4000/"))

    def click(key):
        page.locator(f'[data-act="{key}"]:visible').first.click()

    def check_width():
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")

    with page.expect_file_chooser() as chooser:
        click("add")
    chooser.value.set_files(
        Path(__file__).resolve().parents[1] / "samples/optical/optical_01.jpg"
    )
    page.wait_for_selector(".quick")
    check_width()
    click("focus")
    page.get_by_role("button", name="Left half").click()
    page.get_by_role("button", name="Use selection").click()
    expect(page.locator(".tile .bounds")).to_have_count(1)
    click("quick:statistics")
    expect(page.locator(".answer")).to_have_count(1)
    with page.expect_download() as d:
        page.locator('[data-act^="export:"]').first.click()
    report = json.loads(d.value.path().read_text())
    assert report["trace"]["region"]["normalized_xyxy"] == [0, 0, 0.5, 1]
    assert report["inputs"][0]["region"] == [0, 0, 0.5, 1]
    click("unfocus")
    check_width()
    click("quick:scene")
    page.wait_for_selector(".rank", timeout=180000)
    expect(page.locator(".rank")).to_have_count(3)
    page.get_by_text("Explore 9 local matches").click()
    expect(page.locator(".region-grid button")).to_have_count(9)
    check_width()
    if os.getenv("FOCUS_SCREENSHOT"):
        page.locator(".chat-turn").last.screenshot(path=os.environ["FOCUS_SCREENSHOT"])
    with page.expect_download() as d:
        page.locator('[data-act^="export:"]').last.click()
    report = json.loads(d.value.path().read_text())
    assert len(report["regions"]) == 9 and "region" not in report["trace"]
    page.locator(".region-grid button").nth(4).click()
    expect(page.locator(".region-dialog output")).to_contain_text("source pixels")
    page.get_by_role("button", name="Use selection").click()
    expect(page.locator(".chat-composer .bounds")).to_have_count(1)
    check_width()
    assert not errors, errors
    browser.close()
    print(
        "Mobile upload, focus, cropped measurement, whole-scene follow-up, rankings and exports passed."
    )
