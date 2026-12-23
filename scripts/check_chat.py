"""Browser check for text-only chat, follow-ups and report storage on FastAPI."""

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
            viewport={"width": width, "height": 844}, reduced_motion="reduce"
        )
        errors = []
        page.on("pageerror", lambda err: errors.append(str(err)))
        page.goto(os.getenv("TERRAVISE_URL", "http://localhost:4000/"))

        def submit(message, n):
            page.locator("#question").fill(message)
            page.locator('[data-act="submit"]').click()
            expect(page.locator(".conversation .answer")).to_have_count(
                n, timeout=120000
            )
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
            return page.locator(".conversation .answer").last.inner_text()

        assert "Hi" in submit("Hello!", 1)
        assert "Rayleigh" in submit("Why is the sky blue?", 2)
        if os.getenv("CHAT_MODEL") and width == 390:
            reply = submit("Write a short poem about those colors.", 3)
            print(reply[:300])
            assert len(reply.split()) > 6
            with page.expect_download() as dl:
                page.locator('[data-act^="export:"]').last.click()
            record = json.loads(dl.value.path().read_text())
            assert record["trace"]["context_turns_supplied"] == 2
            assert record["inputs"] == []
        page.reload()
        page.evaluate("location.hash='history'")
        page.locator('[data-act^="open:"]').first.click()
        expect(page.locator(".conversation .answer").nth(1)).to_contain_text("Rayleigh")
        assert not errors, errors
        page.close()
    browser.close()
print("Chat, follow-ups, saved text and responsive layout passed.")
