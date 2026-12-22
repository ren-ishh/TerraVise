"""Download missing benchmark subsets (VRSBench PNGs & CDVQA pairs) cleanly into datasets/."""

from __future__ import annotations

import argparse
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile
from typing import Any, Iterator, Sequence
import zipfile

REPO_ROOT = Path(__file__).resolve().parents[1]


class _HTTPRangeFile(io.RawIOBase):
    """Seekable read-only file over HTTP Range requests for remote ZipFile extraction."""

    def __init__(self, client: Any, url: str, total_size: int) -> None:
        self._client = client
        self._url = url
        self._size = total_size
        self._pos = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            target = offset
        elif whence == io.SEEK_CUR:
            target = self._pos + offset
        elif whence == io.SEEK_END:
            target = self._size + offset
        else:
            raise ValueError(f"Unsupported whence: {whence}")
        if target < 0:
            raise ValueError("Cannot seek before start of stream.")
        self._pos = min(target, self._size)
        return self._pos

    def read(self, size: int = -1) -> bytes:
        if self._pos >= self._size:
            return b""
        if size is None or size < 0:
            end = self._size - 1
        elif size == 0:
            return b""
        else:
            end = min(self._size - 1, self._pos + size - 1)
        resp = self._client.get(
            self._url,
            headers={"Range": f"bytes={self._pos}-{end}"},
        )
        if resp.status_code not in (200, 206):
            raise RuntimeError(f"HTTP Range request failed with status {resp.status_code} for {self._url}")
        data = resp.content
        if resp.status_code == 200:
            data = data[self._pos : end + 1]
        self._pos += len(data)
        return data

    def readinto(self, b: bytearray | memoryview) -> int:
        chunk = self.read(len(b))
        n = len(chunk)
        b[:n] = chunk
        return n


class _IterStreamReader(io.RawIOBase):
    """Wrap an iterator of byte chunks as a readable binary stream for tarfile."""

    def __init__(self, chunks: Iterator[bytes]) -> None:
        self._chunks = chunks
        self._buf = bytearray()

    def readable(self) -> bool:
        return True

    def read(self, size: int = -1) -> bytes:
        if size == 0:
            return b""
        while size < 0 or len(self._buf) < size:
            try:
                nxt = next(self._chunks)
            except StopIteration:
                break
            if nxt:
                self._buf.extend(nxt)
        if size < 0 or len(self._buf) <= size:
            out = bytes(self._buf)
            self._buf.clear()
            return out
        out = bytes(self._buf[:size])
        del self._buf[:size]
        return out

    def readinto(self, b: bytearray | memoryview) -> int:
        chunk = self.read(len(b))
        n = len(chunk)
        b[:n] = chunk
        return n


def _extract_needed_from_zip(
    zf: zipfile.ZipFile,
    needed: set[str],
    output_dir: Path,
) -> set[str]:
    """Extract only files whose basename is in `needed` directly into `output_dir`."""
    extracted: set[str] = set()
    for info in zf.infolist():
        if info.is_dir():
            continue
        name = Path(info.filename).name
        if name not in needed:
            continue
        dst = output_dir / name
        if dst.is_file() and dst.stat().st_size > 0:
            extracted.add(name)
            continue
        with zf.open(info, "r") as src, dst.open("wb") as out:
            shutil.copyfileobj(src, out)
        extracted.add(name)
    return extracted


def _extract_vrsbench_archive_remote(
    repo_id: str,
    archive_name: str,
    needed: set[str],
    output_dir: Path,
) -> set[str]:
    import httpx
    from huggingface_hub import hf_hub_url

    url = hf_hub_url(repo_id=repo_id, filename=archive_name, repo_type="dataset")
    with httpx.Client(follow_redirects=True, timeout=120.0) as client:
        head = client.head(url)
        accept_ranges = head.headers.get("accept-ranges", "").lower()
        content_length = int(head.headers.get("content-length", "0") or 0)
        if accept_ranges != "bytes" or content_length <= 0:
            raise RuntimeError(
                f"Remote range read unavailable for {archive_name} (accept-ranges={accept_ranges!r}, len={content_length})"
            )
        remote_file = io.BufferedReader(_HTTPRangeFile(client, url, content_length), buffer_size=1024 * 1024)
        with zipfile.ZipFile(remote_file, "r") as zf:
            return _extract_needed_from_zip(zf, needed, output_dir)


def _extract_vrsbench_archive_fallback(
    repo_id: str,
    archive_name: str,
    needed: set[str],
    output_dir: Path,
) -> set[str]:
    from huggingface_hub import hf_hub_download

    with tempfile.TemporaryDirectory(prefix="vrsbench_dl_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        archive_path = Path(
            hf_hub_download(
                repo_id=repo_id,
                filename=archive_name,
                repo_type="dataset",
                local_dir=str(tmp_path),
            )
        )
        try:
            with zipfile.ZipFile(archive_path, "r") as zf:
                return _extract_needed_from_zip(zf, needed, output_dir)
        finally:
            if archive_path.exists():
                archive_path.unlink()


def download_vrsbench_images(
    vrsbench_dir: Path = REPO_ROOT / "datasets" / "vrsbench",
    annotations_path: Path | None = None,
    repo_id: str = "xiang709/VRSBench",
) -> dict[str, Any]:
    """Download only the exact 250 PNGs referenced by vrsbench_250.json into datasets/vrsbench/."""
    vrsbench_dir.mkdir(parents=True, exist_ok=True)
    ann_path = annotations_path or (vrsbench_dir / "vrsbench_250.json")
    if not ann_path.is_file():
        raise FileNotFoundError(f"Missing VRSBench annotations file: {ann_path}")

    records = json.loads(ann_path.read_text(encoding="utf-8"))
    needed = {str(row["image"]) for row in records if row.get("image")}
    already = {name for name in needed if (vrsbench_dir / name).is_file() and (vrsbench_dir / name).stat().st_size > 0}
    remaining = needed - already

    if not remaining:
        print(f"[VRSBench] All {len(needed)} images already present in {vrsbench_dir}.")
        return {"total_needed": len(needed), "present": len(needed), "missing": []}

    print(f"[VRSBench] Need {len(remaining)}/{len(needed)} PNGs from {repo_id}...")
    for archive_name in ("Images_val.zip", "Images_train.zip"):
        if not remaining:
            break
        print(f"[VRSBench] Checking {archive_name} for {len(remaining)} images...")
        try:
            got = _extract_vrsbench_archive_remote(repo_id, archive_name, remaining, vrsbench_dir)
        except Exception as exc:
            print(f"[VRSBench] Remote range read failed for {archive_name} ({exc}); falling back to archive download...")
            got = _extract_vrsbench_archive_fallback(repo_id, archive_name, remaining, vrsbench_dir)
        remaining -= got
        print(f"[VRSBench] Extracted {len(got)} from {archive_name}; {len(remaining)} still missing.")

    present = sum(1 for name in needed if (vrsbench_dir / name).is_file())
    missing = sorted(name for name in needed if not (vrsbench_dir / name).is_file())
    return {"total_needed": len(needed), "present": present, "missing": missing}


def _cdvqa_member_target(member_name: str, output_dir: Path) -> Path | None:
    """Map an archive member path inside External_images/CDVQA/ to `output_dir/<filename>`."""
    normalized = member_name.lstrip("./").replace("\\", "/")
    marker = "External_images/CDVQA/"
    idx = normalized.find(marker)
    if idx < 0:
        return None
    rel = normalized[idx + len(marker) :]
    if not rel or "/" in rel or not rel.lower().endswith(".png"):
        return None
    return output_dir / rel


def _stream_cdvqa_from_tar(
    stream_file: Any,
    needed: set[str],
    output_dir: Path,
) -> set[str]:
    extracted: set[str] = set()
    with tarfile.open(fileobj=stream_file, mode="r|gz") as tf:
        for member in tf:
            if not member.isfile():
                continue
            dst = _cdvqa_member_target(member.name, output_dir)
            if dst is None:
                continue
            name = dst.name
            if needed and name not in needed:
                continue
            if dst.is_file() and dst.stat().st_size > 0:
                extracted.add(name)
            else:
                src = tf.extractfile(member)
                if src is not None:
                    with src, dst.open("wb") as out:
                        shutil.copyfileobj(src, out)
                    extracted.add(name)
            if len(extracted) % 250 == 0:
                print(f"[CDVQA] Extracted {len(extracted)}/{len(needed)} PNGs...", flush=True)
            if needed and extracted >= needed:
                break
    return extracted


def download_cdvqa_images(
    cdvqa_root: Path = REPO_ROOT / "datasets" / "cdvqa",
    repo_id: str = "jirvin16/TEOChatlas",
    archive_name: str = "eval/External_images.tar.gz",
) -> dict[str, Any]:
    """Stream/extract External_images/CDVQA/* PNG pairs into datasets/cdvqa/eval/TEOChatlas_images/External_images/CDVQA/."""
    ann_path = cdvqa_root / "eval" / "CDVQA.json"
    if not ann_path.is_file():
        raise FileNotFoundError(f"Missing CDVQA annotations file: {ann_path}")

    output_dir = cdvqa_root / "eval" / "TEOChatlas_images" / "External_images" / "CDVQA"
    output_dir.mkdir(parents=True, exist_ok=True)

    records = json.loads(ann_path.read_text(encoding="utf-8"))
    needed = {Path(str(rel)).name for row in records for rel in row.get("video", [])}
    already = {name for name in needed if (output_dir / name).is_file() and (output_dir / name).stat().st_size > 0}
    remaining = needed - already

    if not remaining:
        print(f"[CDVQA] All {len(needed)} PNGs already present in {output_dir}.")
        return {"total_needed": len(needed), "present": len(needed), "missing": [], "output_dir": str(output_dir)}

    print(f"[CDVQA] Need {len(remaining)}/{len(needed)} PNGs from {repo_id}/{archive_name}...")
    import httpx
    from huggingface_hub import hf_hub_download, hf_hub_url

    url = hf_hub_url(repo_id=repo_id, filename=archive_name, repo_type="dataset")
    try:
        with httpx.Client(follow_redirects=True, timeout=300.0) as client:
            with client.stream("GET", url) as resp:
                resp.raise_for_status()
                stream = _IterStreamReader(resp.iter_bytes(chunk_size=131072))
                _stream_cdvqa_from_tar(stream, needed, output_dir)
    except Exception as exc:
        print(f"[CDVQA] Streaming extraction interrupted ({exc}); falling back to temporary archive download...")
        with tempfile.TemporaryDirectory(prefix="cdvqa_dl_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            archive_path = Path(
                hf_hub_download(
                    repo_id=repo_id,
                    filename=archive_name,
                    repo_type="dataset",
                    local_dir=str(tmp_path),
                )
            )
            try:
                with archive_path.open("rb") as fh:
                    _stream_cdvqa_from_tar(fh, needed, output_dir)
            finally:
                if archive_path.exists():
                    archive_path.unlink()

    present = sum(1 for name in needed if (output_dir / name).is_file() and (output_dir / name).stat().st_size > 0)
    missing = sorted(name for name in needed if not (output_dir / name).is_file())
    print(f"[CDVQA] Done: {present}/{len(needed)} PNGs present in {output_dir}.")
    return {"total_needed": len(needed), "present": present, "missing": missing, "output_dir": str(output_dir)}


def download_legacy_subsets(allow_remote_code: bool = False) -> None:
    """Stream the original BigEarthNet & VRSBench metadata subsets from Hugging Face.

    Remote dataset code is never executed by default. The legacy
    GFM-Bench/BigEarthNet loader may require it; pass
    ``allow_remote_code=True`` (CLI: ``--allow-remote-code``) only for a
    dataset revision you have reviewed and trust.
    """
    from datasets import Dataset, load_dataset

    print("Streaming 2,500 BigEarthNet paired tiles...")
    ds_ben = load_dataset(
        "GFM-Bench/BigEarthNet",
        split="train",
        streaming=True,
        trust_remote_code=allow_remote_code,
    )
    ben_subset = list(ds_ben.take(2500))
    Dataset.from_list(ben_subset).save_to_disk(str(REPO_ROOT / "datasets" / "bigearthnet_subset"))
    print("Saved BigEarthNet subset!")

    print("Streaming 250 VRSBench samples...")
    ds_vrs = load_dataset("xiang709/VRSBench", split="validation", streaming=True, trust_remote_code=False)
    vrs_subset = list(ds_vrs.take(250))
    Dataset.from_list(vrs_subset).save_to_disk(str(REPO_ROOT / "datasets" / "vrsbench"))
    print("Saved VRSBench subset!")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download targeted benchmark image subsets into datasets/.")
    parser.add_argument("--vrsbench-images", action="store_true", help="Download the 250 VRSBench PNGs referenced in vrsbench_250.json.")
    parser.add_argument("--cdvqa-images", action="store_true", help="Extract External_images/CDVQA/* PNG pairs from jirvin16/TEOChatlas.")
    parser.add_argument("--legacy-subsets", action="store_true", help="Run original HF streaming subset downloaders.")
    parser.add_argument(
        "--allow-remote-code",
        action="store_true",
        help="Explicitly allow executing remote dataset code for the legacy BigEarthNet loader. Only use for a reviewed, trusted dataset revision.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    if not (args.vrsbench_images or args.cdvqa_images or args.legacy_subsets):
        print("Specify --vrsbench-images, --cdvqa-images, or --legacy-subsets.")
        return

    if args.legacy_subsets:
        download_legacy_subsets(allow_remote_code=args.allow_remote_code)
    if args.vrsbench_images:
        res = download_vrsbench_images()
        print(json.dumps(res, indent=2))
        if res["missing"]:
            sys.exit(1)
    if args.cdvqa_images:
        res = download_cdvqa_images()
        print(json.dumps(res, indent=2))
        if res["missing"]:
            sys.exit(1)


if __name__ == "__main__":
    main()
