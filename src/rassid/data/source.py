"""Download the pinned source files. A file whose content changed is refused."""

from __future__ import annotations

import hashlib
import urllib.request

from rassid.config import RAW, settings


def _sha256(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch(group: str) -> dict[str, object]:
    """Return {file name: local path} for one group of the configuration, downloading what is missing."""
    source = settings()["sources"][group]
    RAW.mkdir(parents=True, exist_ok=True)
    out = {}
    for name, digest in source["files"].items():
        path = RAW / name
        if not path.exists():
            with urllib.request.urlopen(f"{source['base_url']}/{name}", timeout=120) as reply:
                content = reply.read()
            if hashlib.sha256(content).hexdigest() != digest:
                raise ValueError(f"{name}: the download does not match the recorded checksum")
            path.write_bytes(content)
        elif _sha256(path) != digest:
            raise ValueError(f"{name}: the local file does not match the recorded checksum; delete it and retry")
        out[name] = path
    return out
