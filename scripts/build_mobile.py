"""Package the on-device edition with an allowlist of public, browser-only files."""

import argparse
import json
from pathlib import Path
from shutil import copyfile

ROOT = Path(__file__).resolve().parents[1]


def build(dest, model, dataset):
    import duckdb

    if dest.exists() and any(dest.iterdir()):
        raise ValueError("Supply an empty output directory.")

    def include(src, target):
        path = dest / target
        path.parent.mkdir(parents=True, exist_ok=True)
        copyfile(src, path)

    runtime = ROOT / "preview/node_modules/@wllama"
    if not (runtime / "wllama/esm/index.min.js").is_file():
        raise ValueError(
            "Run npm ci --prefix preview --ignore-scripts before building."
        )
    include(runtime / "wllama/esm/index.min.js", "assets/chat/wllama.js")
    include(runtime / "wllama/esm/wasm/wllama.wasm", "assets/chat/wllama.wasm")
    include(runtime / "wllama-compat/wasm/wllama.wasm", "assets/chat/compat.wasm")
    include(runtime / "wllama/LICENCE", "assets/chat/wllama-license.txt")
    frontend = ROOT / "frontend"
    for name in (
        "catalog.js",
        "script.js",
        "storage.js",
        "focus.js",
        "inspect.js",
        "findings.js",
        "style.css",
        "dialogue.js",
        "chat.json",
    ):
        include(frontend / name, name)
    html = (frontend / "index.html").read_text()
    assert html.count("<body>") == 1
    (dest / "index.html").write_text(
        html.replace("<body>", '<body data-runtime="device">')
    )
    for name in ("device.js", "alignment.js", "pixels.js", "inference.js", "assistant.js"):
        include(ROOT / "preview" / name, name)
    for name in (
        "icons.svg",
        "mark.svg",
        "wordmark.svg",
        "orbit.webp",
        "inter.woff2",
        "inter-license.txt",
        "lucide-license.txt",
    ):
        include(frontend / "assets" / name, "assets/" + name)
    for name in (
        "alps.jpg",
        "bahamas.jpg",
        "egypt.jpg",
        "everest.jpg",
        "NASA-GIBS.txt",
    ):
        include(frontend / "assets/scenes" / name, "assets/scenes/" + name)
    for folder, count, suffixes in [
        ("change_pair", 3, ("before", "after")),
        ("optical_sar_pair", 2, ("optical", "sar")),
    ]:
        for n in range(1, count + 1):
            for suffix in suffixes:
                path = f"samples/{folder}/pair_{n:02}_{suffix}.png"
                include(ROOT / path, path)
    for ext in ("bin", "json"):
        include(model / f"eurosat.{ext}", f"assets/eurosat.{ext}")
    if len(json.loads((model / "eurosat.json").read_text())["labels"]) != 10:
        raise ValueError("Expected the EuroSAT RGB classifier.")
    include(ROOT / "preview/eurosat-license.txt", "assets/eurosat-license.txt")
    # Fixed examples from the held-out split. Preserve JPEG bytes.
    for label in ("Residential_1003", "Forest_100", "River_100"):
        data = duckdb.execute(
            "SELECT image.bytes FROM read_parquet(?) WHERE image_id=?",
            [str(dataset / "test.parquet"), label],
        ).fetchone()[0]
        (dest / f"assets/scenes/{label}.jpg").write_bytes(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--model", type=Path, default=ROOT / "artifacts/mobile")
    args = parser.parse_args()
    build(args.destination, args.model, args.dataset)
