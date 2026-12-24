"""Optional real-browser responsive smoke test (backend or static preview).

TERRAVISE_URL defaults to local FastAPI. CHROMIUM_PATH optionally selects an
installed Chromium executable. No model downloads or synthetic AI answers.
"""
import os
from shutil import which

from playwright.sync_api import expect, sync_playwright

URL = os.getenv("TERRAVISE_URL", "http://localhost:4000/")


def act(page, key):
    button = page.locator(f'[data-act="{key}"]:visible:not([inert] *)')
    if key == "new" and button.count() == 0:
        page.locator("#collapse").click()
    button.first.click()


def go(page, key):
    page.evaluate("(key) => location.hash = key", key)
    page.wait_for_selector(f"body[data-view={key}]")


def no_overflow(page, width):
    size = page.evaluate("({ scroll: document.documentElement.scrollWidth, inner: innerWidth })")
    assert size["scroll"] <= width, (size, page.url)


def check_targets(page, selector):
    for item in page.locator(selector).all():
        if item.is_visible():
            box = item.bounding_box()
            assert box["height"] >= 44, (item.inner_text(), box)


with sync_playwright() as p:
    browser = p.chromium.launch(
        executable_path=os.getenv("CHROMIUM_PATH") or which("chromium"),
        args=["--no-sandbox", "--no-zygote", "--single-process"],
    )
    page = browser.new_page(viewport={"width": 390, "height": 844}, is_mobile=True, has_touch=True)
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(URL)
    page.wait_for_selector("#mobile-nav a")
    PREVIEW = page.locator("body").get_attribute("data-runtime") == "device"
    assert page.locator("#mobile-nav a").count() == 4
    check_targets(page, "#mobile-nav a, #collapse, #bell, .tools button")
    assert page.locator("#mobile-nav [aria-current=page]").inner_text() == "Analyze"
    if os.getenv("MOBILE_SCREENSHOT"):
        page.screenshot(path=os.environ["MOBILE_SCREENSHOT"] + "-home.png")
    page.locator("#collapse").click()
    assert page.locator("#rail").get_attribute("aria-modal") == "true"
    assert page.evaluate("document.querySelector('main').inert")
    expect(page.locator("#drawer-close")).to_be_focused()
    page.keyboard.press("Escape")
    assert not page.evaluate("document.querySelector('main').inert")
    expect(page.locator("#collapse")).to_be_focused()
    page.locator("#collapse").click()
    page.locator('#rail a[href="#settings"]').click()
    page.wait_for_selector('body[data-view="settings"]')
    assert not page.evaluate("document.querySelector('main').inert")
    page.locator('#mobile-nav a[href="#analysis"]').click()
    page.locator("#question").focus()
    assert not page.locator("#mobile-nav").is_visible()
    page.locator("#question").blur()
    assert page.locator("#mobile-nav").is_visible()
    act(page, "sample:2")
    page.wait_for_selector(".tile")
    assert "Auto detect" in page.locator(".tools .mode").inner_text()
    act(page, "submit")
    page.wait_for_selector(".answer")
    assert "14.13%" in page.locator(".answer").inner_text()
    if os.getenv("MOBILE_SCREENSHOT"):
        page.screenshot(path=os.environ["MOBILE_SCREENSHOT"] + "-report.png", full_page=True)
    page.locator('[data-act^="save:"]').first.click()
    page.wait_for_selector(".selected")
    page.locator('#mobile-nav a[href="#history"]').click()
    page.wait_for_selector(".entry")
    go(page, "analysis")
    act(page, "new")
    go(page, "library")
    page.get_by_role("button", name="Rural crossroads", exact=False).click()
    page.wait_for_selector(".split")
    assert page.locator(".tile").count() == 2
    page.locator(".split input").fill("25")
    assert "25%" in page.locator(".split").get_attribute("style")
    no_overflow(page, 390)
    act(page, "use:difference")
    page.wait_for_selector("#question")
    act(page, "submit")
    page.wait_for_selector(".answer")
    assert "%" in page.locator(".answer").inner_text()

    for width, height in [(320, 568), (375, 667), (390, 844), (430, 932), (768, 1024), (1024, 768)]:
        page.set_viewport_size({"width": width, "height": height})
        for key in ("analysis", "library", "compare", "analytics", "history", "saved", "guide", "settings"):
            go(page, key)
            no_overflow(page, width)
        go(page, "analysis")
        if width <= 620:
            assert page.locator("#mobile-nav").is_visible()
            check_targets(page, "#mobile-nav a")
        else:
            assert not page.locator("#mobile-nav").is_visible()
        if width > 820:
            assert page.locator("#rail").is_visible()

    page.set_viewport_size({"width": 320, "height": 568})
    act(page, "new")
    page.wait_for_selector("#question")
    check_targets(page, ".tools button")
    page.locator('[data-act="mode"]').click()
    page.wait_for_selector("dialog[open]")
    assert page.locator("dialog").bounding_box()["width"] <= 320
    act(page, "use:aligned" if PREVIEW else "use:optical_sar")
    check_targets(page, ".tools button")
    no_overflow(page, 320)
    page.locator("#question").blur()
    page.locator("#collapse").click()
    page.set_viewport_size({"width": 1024, "height": 768})
    expect(page.locator("main")).not_to_have_attribute("inert", "")
    assert page.locator("#rail").is_visible()

    assert not errors, errors
    print(f"{'Browser preview' if PREVIEW else 'FastAPI workspace'}: mobile navigation, drawer, controls, sample measurement, report/history, comparison and six viewport widths passed.")
    browser.close()
