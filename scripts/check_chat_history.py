"""Exercise grouped, persistent chat history against a local TerraVise server.

Uses actual bundled sample measurements, not AI fixtures or external checkpoints.
Set TERRAVISE_URL and optional CHROMIUM_PATH like check_workspace.py.
"""
import json
import os
from shutil import which

from playwright.sync_api import sync_playwright

URL = os.getenv("TERRAVISE_URL", "http://localhost:4000/")

with sync_playwright() as p:
    browser = p.chromium.launch(
        executable_path=os.getenv("CHROMIUM_PATH") or which("chromium")
    )
    page = browser.new_page(viewport={"width": 1280, "height": 850}, reduced_motion="reduce")
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))

    def go(key):
        page.evaluate("(key) => location.hash = key", key)
        page.wait_for_selector(f"body[data-view={key}]")

    def act(key):
        page.locator(f'[data-act="{key}"]:visible').first.click()

    def wait_turns(n):
        page.wait_for_function(
            "(n) => document.querySelectorAll('.chat-turn').length === n && "
            "!!document.querySelector('.tools [data-act=submit]')", arg=n
        )

    page.goto(URL)
    page.wait_for_selector("#question")
    act("sample:2")
    page.wait_for_selector(".composer .tile")
    act("submit")
    wait_turns(1)
    first = page.locator(".chat-turn").first
    assert "14.13%" in first.locator(".answer").inner_text()
    first_id = first.get_attribute("data-turn-id")
    page.locator("#question").fill("Measure brightness and contrast")
    act("submit")
    wait_turns(2)
    second_id = page.locator(".chat-turn").last.get_attribute("data-turn-id")
    assert first_id != second_id
    for ident, expected in [(first_id, "green"), (second_id, "statistics")]:
        with page.expect_download() as download:
            act("export:" + ident)
        data = json.loads(download.value.path().read_text())
        assert data["trace"]["task_detected"] == expected
    act("save:" + first_id)
    page.wait_for_selector(f'[data-act="save:{first_id}"].selected')
    go("history")
    page.wait_for_selector(".entry")
    assert page.locator(".entry").count() == 1
    assert "2 turns" in page.locator(".entry").inner_text()
    page.locator("#search").fill("brightness")
    assert page.locator(".entry:visible").count() == 1
    page.reload()
    page.wait_for_selector(".entry")
    page.locator('[data-act^="open:"]').click()
    wait_turns(2)
    assert page.locator(".composer .tile").count() == 0
    # A historic report stores thumbnails, never the original uploaded files.
    # A newly selected original remains attached when selecting a different tool.
    with page.expect_file_chooser() as chooser:
        act("add")
    chooser.value.set_files("frontend/assets/scenes/egypt.jpg")
    page.wait_for_selector(".composer .tile")
    act("mode")
    act("use:green")
    assert page.locator(".composer .tile").count() == 1
    page.locator("#question").fill("Reattached original")
    act("submit")
    wait_turns(3)
    go("saved")
    page.wait_for_selector(".entry")
    assert page.locator(".entry").count() == 1
    act("delete:" + first_id)
    act("erase:" + first_id)
    page.wait_for_selector("dialog", state="hidden")
    go("history")
    page.wait_for_selector(".entry")
    assert "2 turns" in page.locator(".entry").inner_text()
    page.locator('[data-act^="open:"]').click()
    wait_turns(2)
    assert page.locator(f'[data-turn-id="{first_id}"]').count() == 0
    go("history")
    page.locator('[data-act^="delete-chat:"]').click()
    page.locator('[data-act^="erase-chat:"]').click()
    page.wait_for_selector("dialog", state="hidden")
    assert page.locator(".entry").count() == 0
    page.reload()
    page.wait_for_selector("body[data-view=history]")
    assert page.locator(".entry").count() == 0
    assert not errors, errors
    print("Chat history: stacked turns, per-turn downloads, search, persistence, reattachment, individual and conversation deletion passed.")
    browser.close()
