"""Integrity checks for the externally hosted P5 Amazon Reviews bundle."""

import hashlib
from pathlib import PurePosixPath
import stat
import zipfile


P5_SHA256 = "511eba3f76facff1829339c0ef10a273207a25fd8bb97181331505d3cbea7238"
P5_BYTES = 1264485126


def verify_p5_archive(path):
    if not zipfile.is_zipfile(path):
        raise RuntimeError(
            "Amazon data download is not a ZIP archive. Google Drive may have "
            "returned a quota or sign-in page. Remove the downloaded P5_data.zip "
            "and retry later; see docs/reproducibility.md for the pinned checksum."
        )
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != P5_SHA256:
        raise RuntimeError(
            f"Amazon archive SHA-256 mismatch: expected {P5_SHA256}, got "
            f"{digest.hexdigest()}. The source may have changed or the download "
            "may be incomplete. Do not extract it; see docs/reproducibility.md."
        )
    with zipfile.ZipFile(path) as archive:
        for member in archive.infolist():
            path = PurePosixPath(member.filename)
            if path.is_absolute() or ".." in path.parts or "\\" in member.filename or stat.S_ISLNK(member.external_attr >> 16):
                raise RuntimeError("Amazon archive contains an unsafe member path.")
    return digest.hexdigest()
