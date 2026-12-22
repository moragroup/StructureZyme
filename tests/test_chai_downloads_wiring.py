# tests/test_chai_downloads_wiring.py
"""Verify run_chai exports CHAI_DOWNLOADS_DIR from paths.chai_downloads_dir.

chai_lab.utils.paths resolves CHAI_DOWNLOADS_DIR at import time, so run_chai
must set the variable before importing enzymetk.dock_chai_step, must respect
an existing value, and must skip a configured dir that does not exist.
"""
import os
from types import SimpleNamespace

import pandas as pd

import structurezyme.step_runners as sr
from structurezyme.config import PathsConfig, RunConfig


class _NoopChai:
    def __init__(self, *args, **kwargs):
        pass

    def __rlshift__(self, df):
        return df.copy()

    def __rshift__(self, other):
        return self


class _Spec:
    name = "chai"


def _run(monkeypatch, tmp_path, chai_downloads_dir):
    df = pd.DataFrame({"Entry": ["P1"], "Sequence": ["M"],
                      "substrate_smiles": ["CCO"], "enzyme_id": ["P1"]})
    import enzymetk.dock_chai_step as chai_mod
    monkeypatch.setattr(chai_mod, "Chai", _NoopChai, raising=True)
    from structurezyme.steps import save_step
    monkeypatch.setattr(save_step, "Save",
                        lambda *a, **k: type("S", (), {"__rrshift__":
                            lambda self, d: d})(), raising=True)
    cfg = RunConfig(paths=PathsConfig(
        output_root="/o", boltz_cache_dir="/c",
        chai_downloads_dir=chai_downloads_dir))
    ctx = SimpleNamespace(config=cfg)
    monkeypatch.setattr(sr, "_first_input", lambda ctx, spec: df, raising=True)
    monkeypatch.setattr(sr, "_docking_dir", lambda ctx: tmp_path, raising=True)
    sr.run_chai(ctx, _Spec())


def test_run_chai_exports_chai_downloads_dir(tmp_path, monkeypatch):
    monkeypatch.delenv("CHAI_DOWNLOADS_DIR", raising=False)
    weights = tmp_path / "chai_weights"
    weights.mkdir()
    _run(monkeypatch, tmp_path, str(weights))
    assert os.environ.get("CHAI_DOWNLOADS_DIR") == str(weights)


def test_run_chai_does_not_override_existing_env(tmp_path, monkeypatch):
    monkeypatch.setenv("CHAI_DOWNLOADS_DIR", "/pre/selected")
    weights = tmp_path / "chai_weights"
    weights.mkdir()
    _run(monkeypatch, tmp_path, str(weights))
    assert os.environ["CHAI_DOWNLOADS_DIR"] == "/pre/selected"


def test_run_chai_skips_missing_chai_dir(tmp_path, monkeypatch):
    monkeypatch.delenv("CHAI_DOWNLOADS_DIR", raising=False)
    _run(monkeypatch, tmp_path, str(tmp_path / "not_there"))
    assert "CHAI_DOWNLOADS_DIR" not in os.environ


def test_run_chai_skips_when_chai_dir_unset(tmp_path, monkeypatch):
    monkeypatch.delenv("CHAI_DOWNLOADS_DIR", raising=False)
    _run(monkeypatch, tmp_path, None)
    assert "CHAI_DOWNLOADS_DIR" not in os.environ
