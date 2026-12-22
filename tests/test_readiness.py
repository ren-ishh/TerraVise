"""Pass-2 readiness: security headers, one error shape, upload fields.

Offline only: these exercise the lightweight install (no AI deps), the
blocked-fusion path, and framework-level errors.
"""

from __future__ import annotations

import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend import main as backend_main


@pytest.fixture(scope="module")
def client() -> TestClient:
    return TestClient(backend_main.app, raise_server_exceptions=False)


def _png() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (32, 32), (40, 90, 60)).save(buffer, format="PNG")
    return buffer.getvalue()


# ---------------------------------------------------------- security headers


@pytest.mark.parametrize("url", ["/", "/api/health", "/no-such-page.txt"])
def test_security_headers_on_all_responses(client: TestClient, url: str) -> None:
    response = client.get(url)
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["referrer-policy"] == "same-origin"
    assert response.headers["x-frame-options"] == "DENY"
    assert "camera=()" in response.headers["permissions-policy"]
    csp = response.headers["content-security-policy"]
    assert "default-src 'self'" in csp
    assert "script-src 'self'" in csp
    # Inline SVG favicon / CSS texture and base64 evidence need data:;
    # the report download needs blob:.
    assert "img-src 'self' data: blob:" in csp
    assert "object-src 'none'" in csp
    assert "frame-ancestors 'none'" in csp


def test_csp_exempts_swagger_and_redoc_only(client: TestClient) -> None:
    for url in ("/docs", "/redoc"):
        response = client.get(url)
        assert response.status_code == 200
        # CDN/inline assets on those pages would break under the CSP,
        # but the other security headers still apply.
        assert "content-security-policy" not in response.headers
        assert response.headers["x-content-type-options"] == "nosniff"


def test_api_still_gets_no_cache_header(client: TestClient) -> None:
    assert "cache-control" not in client.get("/api/health").headers
    assert client.get("/").headers["cache-control"] == "no-cache"


# ---------------------------------------------------------- one error shape


def test_not_found_uses_error_shape(client: TestClient) -> None:
    response = client.get("/no-such-page.txt")
    assert response.status_code == 404
    assert response.json() == {"error": "Not Found"}


def test_method_not_allowed_uses_error_shape_and_keeps_allow(
    client: TestClient,
) -> None:
    response = client.post("/api/health")
    assert response.status_code == 405
    assert isinstance(response.json()["error"], str)
    assert "GET" in response.headers["allow"]


def test_missing_query_field_uses_error_shape(client: TestClient) -> None:
    response = client.post("/api/ask", data={})
    assert response.status_code == 422
    payload = response.json()
    assert set(payload) == {"error"}
    assert "query" in payload["error"]


# ---------------------------------------------------------- upload fields


def _fusion_files(**extra: tuple[str, bytes, str]) -> dict:
    files = {
        "image1": ("a.png", _png(), "image/png"),
        "image2": ("b.png", _png(), "image/png"),
    }
    files.update(extra)
    return files


_FUSION_DATA = {
    "query": "Fuse these optical and SAR images",
    "modality1": "Optical",
    "modality2": "SAR",
}


def test_third_image_field_is_rejected_not_ignored(client: TestClient) -> None:
    response = client.post(
        "/api/ask",
        data=_FUSION_DATA,
        files=_fusion_files(image3=("c.png", _png(), "image/png")),
    )
    assert response.status_code == 422
    assert "image3" in response.json()["error"]


def test_both_aliases_for_one_slot_are_rejected(client: TestClient) -> None:
    response = client.post(
        "/api/ask",
        data=_FUSION_DATA,
        files=_fusion_files(image_a=("dup.png", _png(), "image/png")),
    )
    assert response.status_code == 422
    assert "image_a" in response.json()["error"]


def test_repeated_image_field_is_rejected(client: TestClient) -> None:
    response = client.post(
        "/api/ask",
        data=_FUSION_DATA,
        files=[
            ("image1", ("a.png", _png(), "image/png")),
            ("image1", ("a2.png", _png(), "image/png")),
            ("image2", ("b.png", _png(), "image/png")),
        ],
    )
    assert response.status_code == 422
    assert "only once" in response.json()["error"]


def test_blocked_fusion_still_works_with_two_images(client: TestClient) -> None:
    if backend_main.model_capability_flags()["optical_sar_fusion_checkpoint"]:
        pytest.skip("fusion checkpoint present; blocked path not applicable")
    response = client.post("/api/ask", data=_FUSION_DATA, files=_fusion_files())
    assert response.status_code == 200
    payload = response.json()
    # No checkpoint in the test environment: honest blocked state.
    assert payload["status"] == "blocked"
    assert payload["confidence"] == 0.0
    assert payload["model_used"] is None
    assert payload["evidence_image"] is None
