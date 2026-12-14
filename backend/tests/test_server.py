import hashlib
import io
import json
from zipfile import ZIP_DEFLATED, ZipFile

import pytest

from backend.app import server


class DownloadResponse(io.BytesIO):
    def geturl(self):
        return "https://github.com/example/model.zip"


def make_model_bundle(model_bytes, metadata):
    bundle = io.BytesIO()
    with ZipFile(bundle, "w", ZIP_DEFLATED) as archive:
        archive.writestr("plantguard_model.pt", model_bytes)
        archive.writestr("model_metadata.json", json.dumps(metadata))
    return bundle.getvalue()


def test_download_model_bundle_verifies_and_writes_files(tmp_path, monkeypatch):
    model_bytes = b"checkpoint"
    metadata = {"checkpoint_sha256": hashlib.sha256(model_bytes).hexdigest()}
    bundle = make_model_bundle(model_bytes, metadata)
    model_path = tmp_path / "models" / "plantguard_model.pt"
    metadata_path = tmp_path / "models" / "model_metadata.json"
    monkeypatch.setattr(server, "MODEL_PATH", model_path)
    monkeypatch.setattr(server, "MODEL_META_PATH", metadata_path)
    monkeypatch.setattr(server, "urlopen", lambda *args, **kwargs: DownloadResponse(bundle))

    server.download_model_bundle("https://github.com/example/model.zip")

    assert model_path.read_bytes() == model_bytes
    assert json.loads(metadata_path.read_text(encoding="utf-8")) == metadata


def test_download_model_bundle_rejects_bad_checkpoint_checksum(tmp_path, monkeypatch):
    model_path = tmp_path / "plantguard_model.pt"
    metadata_path = tmp_path / "model_metadata.json"
    monkeypatch.setattr(server, "MODEL_PATH", model_path)
    monkeypatch.setattr(server, "MODEL_META_PATH", metadata_path)
    monkeypatch.setattr(
        server,
        "urlopen",
        lambda *args, **kwargs: DownloadResponse(
            make_model_bundle(b"checkpoint", {"checkpoint_sha256": "wrong"})
        ),
    )

    with pytest.raises(ValueError, match="checksum"):
        server.download_model_bundle("https://github.com/example/model.zip")
    assert not model_path.exists()
    assert not metadata_path.exists()


def test_download_model_bundle_requires_https():
    with pytest.raises(ValueError, match="HTTPS"):
        server.download_model_bundle("http://example.com/model.zip")
