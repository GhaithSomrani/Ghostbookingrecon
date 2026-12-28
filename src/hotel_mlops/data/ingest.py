"""DVC stage ``ingest``: download the raw dataset and verify its checksum."""

from __future__ import annotations

import argparse
import hashlib
import logging
from pathlib import Path

import requests

from hotel_mlops.config import load_params, path

log = logging.getLogger(__name__)


def sha256_of(file_path: Path) -> str:
    """Return the hex SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with open(file_path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, dest: Path, expected_sha256: str | None = None, timeout: int = 60) -> Path:
    """Download ``url`` to ``dest``; skip if the file already matches the checksum.

    Raises:
        ValueError: if the downloaded file does not match ``expected_sha256``.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and expected_sha256 and sha256_of(dest) == expected_sha256:
        log.info("%s already present and verified", dest)
        return dest

    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=timeout) as resp:
        resp.raise_for_status()
        with open(tmp, "wb") as fh:
            for chunk in resp.iter_content(chunk_size=1 << 20):
                fh.write(chunk)

    if expected_sha256:
        actual = sha256_of(tmp)
        if actual != expected_sha256:
            tmp.unlink(missing_ok=True)
            raise ValueError(f"Checksum mismatch for {url}: {actual} != {expected_sha256}")
    tmp.replace(dest)
    log.info("Downloaded %s -> %s", url, dest)
    return dest


def main() -> None:
    """CLI entry point used by ``dvc.yaml``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--params", default=None)
    args = parser.parse_args()
    params = load_params(args.params)["data"]
    download(params["url"], path(params["raw_path"]), params.get("sha256"))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    main()
