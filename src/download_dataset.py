"""Downloader dataset Kaggle atrithakar/banana-classification dengan Range-chunked 16 MB."""

from __future__ import annotations

import os
import zipfile

import requests

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
ZIP_PATH = os.path.join(DATA_DIR, "banana_classification.zip")
EXTRACT_DIR = os.path.join(DATA_DIR, "banana_classification")
DATASET_URL = "https://www.kaggle.com/api/v1/datasets/download/atrithakar/banana-classification"
CHUNK_BYTES = 16 * 1024 * 1024  # 16 MB per HTTP Range request


def _dataset_already_extracted(extract_dir: str) -> bool:
    if not os.path.isdir(extract_dir):
        return False
    for _, dirs, _ in os.walk(extract_dir):
        lower_dirs = {d.lower() for d in dirs}
        if {"unripe", "ripe", "overripe", "rotten"}.issubset(lower_dirs):
            return True
    return False


def _resolve_signed_url() -> tuple[str, int]:
    resp = requests.get(DATASET_URL, allow_redirects=True, stream=True, timeout=(10, 20))
    try:
        resp.raise_for_status()
        signed_url = resp.url
        total_size = int(resp.headers["Content-Length"])
    finally:
        resp.close()
    return signed_url, total_size


def download_and_extract() -> str:
    if _dataset_already_extracted(EXTRACT_DIR):
        print(f"Dataset sudah tersedia di {EXTRACT_DIR}", flush=True)
        return EXTRACT_DIR

    os.makedirs(DATA_DIR, exist_ok=True)
    signed_url, total_size = _resolve_signed_url()
    print(f"Total ukuran dataset: {total_size} bytes ({total_size / 1e6:.2f} MB)", flush=True)

    pos = os.path.getsize(ZIP_PATH) if os.path.isfile(ZIP_PATH) else 0
    if pos > total_size:
        os.remove(ZIP_PATH)
        pos = 0

    while pos < total_size:
        end = min(pos + CHUNK_BYTES - 1, total_size - 1)
        expected_len = end - pos + 1

        success = False
        for attempt in range(1, 6):
            try:
                r = requests.get(
                    signed_url,
                    headers={"Range": f"bytes={pos}-{end}"},
                    stream=True,
                    timeout=(10, 30),
                )
                try:
                    if r.status_code not in (200, 206):
                        raise RuntimeError(f"Unexpected status {r.status_code}")
                    buf = bytearray()
                    for piece in r.iter_content(chunk_size=1024 * 1024):
                        if piece:
                            buf.extend(piece)
                finally:
                    r.close()

                if len(buf) != expected_len:
                    raise RuntimeError(f"Incomplete chunk: got {len(buf)} expected {expected_len}")

                mode = "ab" if pos > 0 else "wb"
                with open(ZIP_PATH, mode) as f:
                    f.write(buf)
                pos += expected_len
                print(
                    f"Chunk {pos}/{total_size} ({pos / 1e6:.1f}/{total_size / 1e6:.1f} MB)",
                    flush=True,
                )
                success = True
                break
            except (requests.RequestException, RuntimeError) as exc:
                print(f"Retry {attempt}/5 pada offset {pos}: {exc}", flush=True)
                signed_url, _ = _resolve_signed_url()

        if not success:
            raise RuntimeError(f"Gagal mengunduh chunk pada offset {pos} setelah 5 percobaan.")

    if not zipfile.is_zipfile(ZIP_PATH):
        raise RuntimeError(f"File {ZIP_PATH} bukan arsip ZIP yang valid.")

    print(f"Mengekstrak arsip ke {EXTRACT_DIR}...", flush=True)
    os.makedirs(EXTRACT_DIR, exist_ok=True)
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        zf.extractall(EXTRACT_DIR)

    if not _dataset_already_extracted(EXTRACT_DIR):
        raise RuntimeError(f"Ekstraksi selesai tetapi 4 folder kelas tidak ditemukan di {EXTRACT_DIR}")

    print(f"Dataset siap digunakan di {EXTRACT_DIR}", flush=True)
    return EXTRACT_DIR


if __name__ == "__main__":
    download_and_extract()
