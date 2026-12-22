"""Offline static-frontend contract tests plus cache-header behaviour.

These assert stable contracts (IDs, references, metadata, accessibility
hooks) rather than exact copy or layout, so a visual redesign can proceed
without breaking them -- and a redesign that breaks a contract fails loudly.
No network, browser, model, or dataset access is required.
"""

from __future__ import annotations

import re
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

import pytest
from fastapi.testclient import TestClient

from backend import main as backend_main

REPO_ROOT = Path(__file__).resolve().parents[1]
FRONTEND = REPO_ROOT / "frontend"
INDEX = FRONTEND / "index.html"
SCRIPTS = ("script.js",)


class _Page(HTMLParser):
    """Collect the contract-relevant facts from index.html."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.tags: Counter[str] = Counter()
        self.ids: list[str] = []
        self.tag_by_id: dict[str, str] = {}
        self.refs: list[tuple[str, str, str]] = []  # (tag, attr, value)
        self.metas: dict[str, str] = {}
        self.html_attrs: dict[str, str | None] = {}
        self.aria_live: list[str] = []
        self.title_parts: list[str] = []
        self._in_title = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.tags[tag] += 1
        attr = dict(attrs)
        if tag == "html":
            self.html_attrs = attr
        if tag == "title":
            self._in_title = True
        element_id = attr.get("id")
        if element_id:
            self.ids.append(element_id)
            self.tag_by_id.setdefault(element_id, tag)
        for name in ("src", "href"):
            if attr.get(name):
                self.refs.append((tag, name, attr[name] or ""))
        if tag == "meta" and attr.get("name"):
            self.metas[(attr["name"] or "").lower()] = attr.get("content") or ""
        if attr.get("aria-live"):
            self.aria_live.append((attr["aria-live"] or "").lower())

    def handle_endtag(self, tag: str) -> None:
        if tag == "title":
            self._in_title = False

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title_parts.append(data)


@pytest.fixture(scope="module")
def page() -> _Page:
    parsed = _Page()
    parsed.feed(INDEX.read_text(encoding="utf-8"))
    parsed.close()
    return parsed


def _is_local_ref(value: str) -> bool:
    return not value.startswith(("#", "data:", "mailto:", "tel:", "javascript:"))


# ------------------------------------------------------------- structure


def test_index_html_parses_with_document_structure(page: _Page) -> None:
    raw = INDEX.read_text(encoding="utf-8").lstrip()
    assert raw.lower().startswith("<!doctype html")
    for tag in ("html", "head", "body"):
        assert page.tags[tag] == 1, f"expected exactly one <{tag}>"
    assert "".join(page.title_parts).strip(), "page needs a non-empty <title>"


def test_no_duplicate_ids(page: _Page) -> None:
    duplicates = sorted(i for i, count in Counter(page.ids).items() if count > 1)
    assert not duplicates, f"duplicate element ids: {duplicates}"


def test_html_lang_attribute(page: _Page) -> None:
    assert (page.html_attrs.get("lang") or "").strip(), "<html> needs a lang attribute"


def test_meta_viewport_description_and_theme_color(page: _Page) -> None:
    assert "width=device-width" in page.metas.get("viewport", "")
    assert page.metas.get("description", "").strip(), "missing meta description"
    assert page.metas.get("theme-color", "").strip(), "missing meta theme-color"


def test_aria_live_region_present(page: _Page) -> None:
    assert page.aria_live, "no aria-live region for status announcements"
    assert set(page.aria_live) <= {"polite", "assertive", "off"}
    assert {"polite", "assertive"} & set(page.aria_live)


def test_upload_controls_are_buttons(page: _Page) -> None:
    source = (FRONTEND / "script.js").read_text(encoding="utf-8")
    # New workspace creates the upload button from its shared button helper.
    assert '<button type="button"' in source
    assert 'btn("add", "paperclip"' in source
    assert 'Attach PNG, JPEG or GeoTIFF' in source
    assert 'case "add":' in source


@pytest.mark.parametrize("script", SCRIPTS)
def test_dom_targets_exist_in_shell_or_rendered_templates(page: _Page, script: str) -> None:
    source = (FRONTEND / script).read_text(encoding="utf-8")
    targets = set(re.findall(r'\$\("#([\w-]+)"\)', source))
    dynamic = set(re.findall(r'id="([\w-]+)"', source))
    assert targets
    assert not targets - set(page.ids) - dynamic


def test_no_external_resources(page: _Page) -> None:
    external = [
        value
        for _tag, _attr, value in page.refs
        if value.lower().startswith(("http://", "https://", "//"))
    ]
    assert not external, f"frontend must be self-contained, external refs: {external}"


def test_local_references_exist_on_disk(page: _Page) -> None:
    missing = []
    for _tag, _attr, value in page.refs:
        if not _is_local_ref(value):
            continue
        path_part = unquote(urlsplit(value).path)
        if not path_part:
            continue
        target = (FRONTEND / path_part.lstrip("/")).resolve()
        if FRONTEND.resolve() not in target.parents or not target.is_file():
            missing.append(value)
    assert not missing, f"local src/href references missing on disk: {missing}"


def test_local_css_and_js_are_cache_busted(page: _Page) -> None:
    unversioned = []
    for _tag, _attr, value in page.refs:
        if not _is_local_ref(value):
            continue
        split = urlsplit(value)
        if Path(split.path).suffix.lower() in {".css", ".js"} and not re.search(
            r"(?:^|&)v=[^&]+", split.query
        ):
            unversioned.append(value)
    assert not unversioned, f"local css/js links need a ?v= cache-buster: {unversioned}"


def test_prefers_reduced_motion_is_handled() -> None:
    sources = [
        path.read_text(encoding="utf-8")
        for path in sorted(FRONTEND.glob("*.css")) + sorted(FRONTEND.glob("*.js"))
    ]
    assert sources
    assert any("prefers-reduced-motion" in source for source in sources), (
        "neither CSS nor JS handles prefers-reduced-motion"
    )


# ---------------------------------------------------------- cache headers


@pytest.fixture(scope="module")
def client() -> TestClient:
    return TestClient(backend_main.app)


@pytest.mark.parametrize(
    ("path", "query", "expected"),
    [
        ("/", "", "no-cache"),
        ("/index.html", "", "no-cache"),
        ("/style.css", "v=20261220a", "public, max-age=604800, immutable"),
        ("/script.js", "v=1", "public, max-age=604800, immutable"),
        ("/assets/logo.png", "v=2", "public, max-age=604800, immutable"),
        ("/assets/logo.png", "", "public, max-age=604800"),
        # Unversioned code outside assets/ must revalidate, never go stale.
        ("/style.css", "", "no-cache"),
        ("/intro.js", "", "no-cache"),
        ("/api/health", "", None),
        ("/api/ask", "v=1", None),
    ],
)
def test_cache_control_decision(path: str, query: str, expected: str | None) -> None:
    assert backend_main._cache_control_for(path, query) == expected


def test_html_is_served_no_cache(client: TestClient) -> None:
    for url in ("/", "/index.html"):
        response = client.get(url)
        assert response.status_code == 200
        assert "text/html" in response.headers["content-type"]
        assert response.headers["cache-control"] == "no-cache"


def test_versioned_assets_are_immutable(client: TestClient) -> None:
    for url in ("/style.css?v=contract-test", "/script.js?v=contract-test"):
        response = client.get(url)
        assert response.status_code == 200
        assert response.headers["cache-control"] == "public, max-age=604800, immutable"


def test_unversioned_asset_is_cacheable_but_not_immutable(client: TestClient) -> None:
    pngs = sorted((FRONTEND / "assets").glob("*.png"))
    assert pngs, "expected at least one png under frontend/assets/"
    response = client.get(f"/assets/{pngs[0].name}")
    assert response.status_code == 200
    assert response.headers["cache-control"] == "public, max-age=604800"


def test_unversioned_code_revalidates(client: TestClient) -> None:
    response = client.get("/style.css")
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-cache"


def test_api_responses_get_no_cache_header(client: TestClient) -> None:
    response = client.get("/api/health")
    assert response.status_code == 200
    assert "cache-control" not in response.headers


def test_phone_navigation_present_in_both_shells() -> None:
    for shell, script in ((INDEX, FRONTEND / "script.js"),
                          (REPO_ROOT / "preview/index.html", REPO_ROOT / "preview/workspace.js")):
        page = _Page()
        page.feed(shell.read_text(encoding="utf-8"))
        assert page.tag_by_id["mobile-nav"] == "nav"
        text = shell.read_text(encoding="utf-8")
        assert 'aria-controls="rail"' in text and 'aria-expanded="false"' in text
        source = script.read_text(encoding="utf-8")
        assert '["analysis", "Analyze"]' in source
        assert '["library", "Library"]' in source
        assert '["compare", "Compare"]' in source
        assert '["history", "History"]' in source
        assert 'aria-current="page"' in source
        assert '$("main").inert = open' in source
