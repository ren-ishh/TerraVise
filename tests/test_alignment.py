"""Fixed, known geometry exercises the real measurement path with no weights."""

from base64 import b64decode
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from agent.tools.alignment import estimate
from backend.main import app
from tests.test_evidence_engine import ask


def upload(arr):
    out = BytesIO()
    Image.fromarray(arr).save(out, format="PNG")
    return ("test.png", out.getvalue(), "image/png")


def texture():
    return np.random.default_rng(41).integers(20, 180, (128, 160, 3), dtype=np.uint8)


@pytest.mark.parametrize("dx,dy", [(0, 0), (-3, 4), (5, -7), (8, 8), (-8, 0)])
def test_offset_overlap_and_real_change(dx, dy):
    a = texture()
    b = np.roll(a, shift=(dy, dx), axis=(0, 1))
    b[48:55, 62:69] = 255
    res = ask("Align and compare these images", upload(a), upload(b)).json()
    assert res["trace"]["task_detected"] == "aligned"
    shift = res["alignment"]
    assert (shift["dx"], shift["dy"]) == (dx, dy)
    assert shift["marked"] == 49
    assert shift["overlap_pixels"] == (160 - abs(dx)) * (128 - abs(dy))
    assert res["confidence"] is None
    if dx or dy:
        assert shift["raw_marked"] > shift["marked"]


def test_reject_unsupported_and_ambiguous_cases():
    a = texture()
    f = upload(a)
    assert ask("align images", f).status_code == 422
    assert ask("align images", f, f, modality1="SAR").status_code == 422
    assert ask("align images", f, upload(a[:110])).status_code == 422
    for arr in (np.zeros_like(a), np.tile(a[:4, :4], (32, 40, 1))):
        res = ask("align images", upload(arr), upload(arr)).json()
        assert res["answer_status"] == "uncertain" and "alignment" not in res
        assert "After alignment" not in res["metrics"]
    for b in (np.roll(a, 9, axis=0), np.flip(a, axis=1)):
        assert estimate(Image.fromarray(a), Image.fromarray(b)) is None


def test_demo_pair():
    path = Path(__file__).resolve().parents[1] / "samples/change_pair"
    a, b = [
        ("sample.png", (path / f"pair_01_{key}.png").read_bytes(), "image/png")
        for key in ("before", "after")
    ]
    res = ask("Measure", a, b, task="aligned").json()
    shift = res["alignment"]
    assert shift["raw_marked"] > shift["marked"]
    assert (shift["dx"], shift["dy"]) == (4, 5)


def test_exif_orientation_matches_focus():
    # Red on the left rotates to the top with orientation 6.
    im = Image.new("RGB", (160, 80), "red")
    im.paste("green", (80, 0, 160, 80))
    buf = BytesIO()
    im.save(buf, format="JPEG", exif=_oriented())
    photo = ("phone.jpg", buf.getvalue(), "image/jpeg")
    preview = TestClient(app).post("/api/preview", files={"image": photo}).json()
    assert (preview["width"], preview["height"]) == (80, 160)

    def metadata(url):
        return Image.open(BytesIO(b64decode(url.split(",")[1]))).getexif()

    assert 315 not in metadata(preview["src"])
    report = ask("Review", photo, task="manual_count").json()
    assert 315 not in metadata(report["evidence_image"])
    assert report["confidence"] is None and "No points marked" in report["answer"]
    res = ask("green cover", photo, region="[0,0.5,1,1]").json()
    assert "100.00%" in res["answer"]
    assert res["trace"]["region"]["source_xyxy"] == [0, 80, 80, 160]


def _oriented():
    metadata = Image.Exif()
    metadata[274] = 6
    metadata[315] = "private camera owner"
    return metadata.tobytes()
