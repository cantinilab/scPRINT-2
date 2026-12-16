"""Isolate test outputs and never touch the user's LaminDB configuration."""

import os
import tempfile

import pytest

_settings = tempfile.TemporaryDirectory()
os.environ["LAMIN_SETTINGS_DIR"] = _settings.name


@pytest.fixture(autouse=True)
def go_to_tmpdir(tmp_path, monkeypatch):
    """Keep inference outputs and trainer logs inside the test directory."""
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def ontology_db(tmp_path):
    """Provision a temporary registry for the opt-in network integration test."""
    if os.environ.get("SCPRINT_RUN_INTEGRATION") != "1":
        pytest.skip("set SCPRINT_RUN_INTEGRATION=1 to download ontologies and weights")

    import lamindb as ln

    name = "test-scprint"
    ln.setup.init(storage=str(tmp_path / "storage"), name=name, modules="bionty")
    try:
        yield
    finally:
        ln.setup.delete(name, force=True)
