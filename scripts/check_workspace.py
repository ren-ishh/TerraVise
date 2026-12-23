"""Optional Playwright smoke check. Run against a local TerraVise instance from the repo root."""

import json
import os
from shutil import which

from playwright.sync_api import expect, sync_playwright

with sync_playwright() as p:
    b = p.chromium.launch(executable_path=os.getenv("CHROMIUM_PATH") or which("chromium"))
    page = b.new_page(viewport={"width": 1360, "height": 840})
    issues = []
    page.on("pageerror", lambda e: issues.append(str(e)))
    page.on("console", lambda e: print(e.text[:100]) if e.type == "error" else None)
    page.set_default_timeout(20000)
    page.goto(os.getenv("TERRAVISE_URL", "http://localhost:4000/"))

    def act(s):
        page.locator(f'[data-act="{s}"]:visible').first.click()

    def go(s):
        page.locator(f'#rail [href="#{s}"]').last.click()
        page.wait_for_selector(f"body[data-view={s}]")

    act("sample:2")
    page.wait_for_selector(".tile")
    act("submit")
    page.wait_for_selector(".answer")
    assert "%" in page.locator(".answer").inner_text()
    page.locator('[data-act^="save:"]').click()
    page.wait_for_selector(".selected")
    with page.expect_download() as d:
        page.locator('[data-act^="export:"]').first.click()
    assert json.loads(d.value.path().read_text())["trace"]["task_detected"] == "green"
    act("bell")
    page.wait_for_selector("dialog .option")
    act("close")
    go("saved")
    page.reload()
    page.wait_for_selector(".entry")
    page.locator("#search").fill("zzzz")
    assert page.locator(".entry:visible").count() == 0
    page.locator("#search").fill("nile")
    page.locator('[data-act^="open:"]').click()
    page.wait_for_selector(".answer")
    go("analytics")
    page.wait_for_selector('[role="meter"]')
    go("settings")
    act("profile")
    page.locator("dialog input").fill("Tessa")
    page.locator("dialog form button").click()
    page.reload()
    page.wait_for_selector(".profile:has-text('Tessa')")
    act("new")
    go("library")
    page.wait_for_selector("[data-tif][src]")
    act("sample:6")
    page.wait_for_selector(".split")
    act("swap")
    act("use:difference")
    act("submit")
    page.wait_for_selector(".answer")
    assert "%" in page.locator(".answer").inner_text()
    act("new")
    go("guide")
    act("use:statistics")
    with page.expect_file_chooser() as fc:
        act("add")
    fc.value.set_files("samples/optical_sar_pair/pair_03_sar.tif")
    page.wait_for_selector(".tile")
    page.locator("select").select_option("SAR")
    page.wait_for_selector("select:enabled")
    act("submit")
    page.wait_for_selector(".answer")
    go("history")
    assert page.locator(".entry").count() == 3
    page.locator("[data-act^='delete:']").first.click()
    page.locator("[data-act^='erase:']").click()
    page.wait_for_selector("dialog", state="hidden")
    assert page.locator(".entry").count() == 2
    act("new")
    go("library")
    act("sample:9")
    page.wait_for_selector(".tile")
    act("submit")
    page.wait_for_selector(".answer")
    assert "radar" in page.locator(".answer").inner_text()
    page.locator('[data-act^="edit:"]').last.click()
    page.locator("#question").fill("Map pixel differences")
    page.keyboard.press("Enter")
    expect(page.locator(".chat-turn")).to_have_count(2)
    assert "%" in page.locator(".chat-turn .answer").last.inner_text()
    go("settings")
    act("clear")
    act("erase")
    go("history")
    page.wait_for_selector("#content a")
    assert page.locator(".entry").count() == 0
    act("new")
    for w, h in [(320, 720), (390, 844), (768, 1024), (1024, 768)]:
        page.set_viewport_size(dict(width=w, height=h))
        for key in [
            "analysis",
            "library",
            "compare",
            "guide",
            "analytics",
            "settings",
            "saved",
            "history",
        ]:
            page.evaluate("location.hash='" + key + "'")
            page.wait_for_selector("body[data-view=" + key + "]")
            if page.evaluate("document.body.scrollWidth") > w:
                issues.append((w, key))
    print("Workspace checks completed. Issues", issues)
    assert not issues
