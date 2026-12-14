"""Prepare an optional deployed model bundle and start the API server."""
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
from urllib.parse import urlparse
from urllib.request import urlopen
from zipfile import ZipFile

import uvicorn

from backend.app.config import MODEL_META_PATH, MODEL_PATH

MAX_MODEL_BUNDLE_BYTES = 64 * 1024 * 1024
MODEL_BUNDLE_FILES = {"plantguard_model.pt", "model_metadata.json"}


def _write_atomically(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
        file.write(content)
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def download_model_bundle(url: str) -> None:
    parsed_url = urlparse(url)
    if parsed_url.scheme != "https" or not parsed_url.netloc:
        raise ValueError("MODEL_BUNDLE_URL must be an HTTPS URL")

    with urlopen(url, timeout=60) as response:
        if urlparse(response.geturl()).scheme != "https":
            raise ValueError("Model bundle download must remain on HTTPS")
        bundle = response.read(MAX_MODEL_BUNDLE_BYTES + 1)
    if len(bundle) > MAX_MODEL_BUNDLE_BYTES:
        raise ValueError("Model bundle exceeds the 64 MiB limit")

    with ZipFile(io.BytesIO(bundle)) as archive:
        entries = archive.infolist()
        if {entry.filename for entry in entries} != MODEL_BUNDLE_FILES or len(entries) != len(MODEL_BUNDLE_FILES):
            raise ValueError("Model bundle must contain exactly the model checkpoint and metadata")
        if any(entry.file_size > MAX_MODEL_BUNDLE_BYTES for entry in entries):
            raise ValueError("A model bundle file exceeds the 64 MiB limit")
        model_bytes = archive.read("plantguard_model.pt")
        metadata_bytes = archive.read("model_metadata.json")

    metadata = json.loads(metadata_bytes)
    if not isinstance(metadata, dict):
        raise ValueError("Model bundle metadata must be a JSON object")
    checksum = hashlib.sha256(model_bytes).hexdigest()
    if checksum != metadata.get("checkpoint_sha256"):
        raise ValueError("Model bundle checkpoint checksum does not match its metadata")

    _write_atomically(MODEL_PATH, model_bytes)
    _write_atomically(MODEL_META_PATH, metadata_bytes)


def main() -> None:
    bundle_url = os.getenv("MODEL_BUNDLE_URL")
    if bundle_url:
        download_model_bundle(bundle_url)
    port = int(os.getenv("PORT", "8000"))
    if not 1 <= port <= 65535:
        raise ValueError("PORT must be between 1 and 65535")
    uvicorn.run("backend.app.main:app", host="0.0.0.0", port=port, limit_concurrency=32)


if __name__ == "__main__":
    main()
