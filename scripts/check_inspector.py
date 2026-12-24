"""Exercise the real alignment, touch controls and review persistence in Chromium."""

import json
import os
from shutil import which

from playwright.sync_api import expect, sync_playwright

with sync_playwright() as p:
    browser = p.chromium.launch(
        executable_path=os.getenv("CHROMIUM_PATH") or which("chromium")
    )
    for width in (390, 1280):
        page = browser.new_page(
            viewport={"width": width, "height": 844},
            reduced_motion="reduce",
            is_mobile=width < 500,
            has_touch=True,
        )
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.set_default_timeout(12500)
        page.goto(os.getenv("TERRAVISE_URL", "http://127.0.0.1:4000/"))

        def act(name):
            page.locator(f'[data-act="{name}"]:visible').first.click()

        def tool(name):
            return page.locator(f'dialog [data-tool="{name}"]')

        def check_width():
            assert page.evaluate(
                "document.documentElement.scrollWidth <= innerWidth && document.querySelector('dialog').scrollWidth<=document.querySelector('dialog').clientWidth+1"
            )

        page.wait_for_selector("#question")
        page.evaluate("location.hash='compare'")
        page.get_by_role("button", name="Rural crossroads", exact=False).click()
        page.wait_for_selector(".split")
        act("quick:aligned")
        expect(page.locator(".answer")).to_contain_text("overlapping pixels")
        page.locator(".review-tools button").first.click()
        canvas = page.locator("dialog canvas")
        canvas.wait_for()
        check_width()
        tool("1").click()
        expect(tool("1")).to_have_attribute("aria-pressed", "true")
        tool("2").click()
        page.locator("dialog input[type=range]").press("Home")
        tool("0").click()
        tool("in").click()
        expect(tool("fit")).to_have_text("2×")
        tool("mark").click()
        rect = canvas.bounding_box()
        page.touchscreen.tap(
            rect["x"] + rect["width"] / 2, rect["y"] + rect["height"] / 2
        )
        for _ in range(5):
            canvas.press("Shift+ArrowRight")
        canvas.press("Enter")
        expect(page.locator("dialog output")).to_have_text("2 markers")
        tool("undo").click()
        expect(page.locator("dialog output")).to_have_text("1 marker")
        tool("redo").click()
        expect(page.locator("dialog output")).to_have_text("2 markers")
        tool("fit").click()
        check_width()
        if os.getenv("INSPECT_SHOTS"):
            page.screenshot(path=os.environ["INSPECT_SHOTS"] + str(width) + ".png")
        with page.expect_download() as dl:
            tool("export").click()
        assert dl.value.path().read_bytes().startswith(b"\x89PNG")
        tool("apply").click()
        expect(page.locator(".review-tools em")).to_contain_text("2")
        page.reload()
        page.wait_for_selector("#question")
        page.evaluate("location.hash='history'")
        page.locator('[data-act^="open:"]').first.click()
        expect(page.locator(".review-tools em")).to_contain_text("2")
        with page.expect_download() as dl:
            page.locator('[data-act^="export:"]').first.click()
        report = json.loads(dl.value.path().read_text())
        assert report["alignment"]["dx"] == 4
        assert report["review"]["count"] == 2 and report["review"]["method"] == "manual"
        assert report["review"]["width"] == 252 and report["review"]["height"] == 251
        assert len(report["review"]["points"]) == 2
        page.locator(".review-tools button").first.click()
        expect(page.locator("dialog output")).to_have_text("2 markers")
        tool("undo").click()
        act("close")
        expect(page.locator(".review-tools em")).to_contain_text("2")
        before = []
        page.on(
            "request",
            lambda req: before.append(req.url) if "/api/ask" in req.url else None,
        )
        page.locator('[data-act^="explain:"]').first.click()
        expect(page.locator(".conversation .answer").first).to_contain_text("8,304")
        page.locator("#question").fill("How many did I mark?")
        act("submit")
        expect(page.locator(".conversation .answer").last).to_contain_text(
            "You marked 2"
        )
        page.locator('[data-act^="source:"]').last.click()
        assert before == [], before
        with page.expect_file_chooser() as fc:
            act("add")
        fc.value.set_files("frontend/assets/scenes/egypt.jpg")
        act("quick:manual_count")
        page.locator(".review-tools").last.locator("button").first.click()
        expect(tool("mark")).to_have_attribute("aria-pressed", "true")
        canvas.click()
        tool("apply").click()
        expect(page.locator(".answer").last).to_contain_text("You marked 1 point")
        assert not errors, errors
        print(width, report["metrics"], report["review"])
        page.close()
    browser.close()
