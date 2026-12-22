"""run_squidly model_folder wiring tests.

``run_squidly`` must forward a configured weights dir
(``ctx.config.paths.squidly_weights_dir`` or the ``model_folder`` step
option) as ``Squidly(model_folder=...)`` -> the squidly CLI's
``--model-folder`` -- but only when the path actually exists on disk.
A configured-but-missing path (fresh checkout, host without the shared
weights) logs a note and omits ``model_folder`` so squidly falls back to
its packaged ``models/`` directory instead of breaking existing envs.

The step also seeds shared ESM2 ``torch_home`` checkpoints (symlinked
from ``<weights_dir>/../torch_home/hub/checkpoints`` into the active
``TORCH_HOME`` hub cache) so GPU nodes never re-download the ~5.3 GB
backbone per node/user.
"""
from __future__ import annotations

import logging
import types

import pandas as pd


class _FakeLayout:
    def __init__(self, root):
        self.root = root


class _FakeRuntime:
    num_threads = 1


class _FakePaths:
    def __init__(self, squidly_weights_dir):
        self.squidly_weights_dir = squidly_weights_dir


class _FakeConfig:
    def __init__(self, opts, squidly_weights_dir=None):
        self._opts = opts
        self.runtime = _FakeRuntime()
        self.paths = _FakePaths(squidly_weights_dir)

    def step_options(self, name):
        return self._opts


class _FakeCtx:
    def __init__(self, tmp_path, opts, squidly_weights_dir=None):
        self.layout = _FakeLayout(tmp_path)
        self.config = _FakeConfig(opts, squidly_weights_dir)

    def checkpoint_path(self, name):
        return self.layout.root / f"{name}.pkl"


class _RecordingSquidly:
    """Captures the kwargs run_squidly hands to Squidly."""

    last_kwargs: dict | None = None

    def __init__(self, **kwargs):
        _RecordingSquidly.last_kwargs = dict(kwargs)

    def execute(self, df):
        out = df.copy()
        out["Squidly_CR_Position"] = ""
        return out


def _run(monkeypatch, tmp_path, opts, squidly_weights_dir=None):
    import structurezyme.step_runners as sr
    from structurezyme.steps import squidly_step

    _RecordingSquidly.last_kwargs = None
    monkeypatch.setattr(squidly_step, "Squidly", _RecordingSquidly)

    seed = pd.DataFrame({
        "Entry": ["E1"],
        "Sequence": ["MKAT"],
        "substrate_smiles": ["CCO"],
    })
    tmp_path.mkdir(parents=True, exist_ok=True)
    seed.to_pickle(tmp_path / "_input.pkl")

    ctx = _FakeCtx(tmp_path, opts, squidly_weights_dir)
    spec = types.SimpleNamespace(inputs=[])
    return sr.run_squidly(ctx, spec)


def test_run_squidly_passes_existing_weights_dir(monkeypatch, tmp_path):
    weights = tmp_path / "squidly_weights"
    weights.mkdir()
    _run(monkeypatch, tmp_path, {"enabled": True}, str(weights))
    assert _RecordingSquidly.last_kwargs["model_folder"] == str(weights)


def test_run_squidly_omits_model_folder_when_path_missing(
    monkeypatch, tmp_path, caplog
):
    with caplog.at_level(logging.INFO, logger="structurezyme.step_runners"):
        _run(monkeypatch, tmp_path, {"enabled": True},
             str(tmp_path / "does_not_exist"))
    assert _RecordingSquidly.last_kwargs["model_folder"] is None
    assert any("does not exist" in r.getMessage() for r in caplog.records)


def test_run_squidly_omits_model_folder_when_unconfigured(monkeypatch, tmp_path):
    _run(monkeypatch, tmp_path, {"enabled": True}, None)
    assert _RecordingSquidly.last_kwargs["model_folder"] is None


def test_run_squidly_step_option_overrides_config_path(monkeypatch, tmp_path):
    weights = tmp_path / "squidly_weights"
    weights.mkdir()
    other = tmp_path / "other_weights"
    other.mkdir()
    _run(monkeypatch, tmp_path,
         {"enabled": True, "model_folder": str(other)}, str(weights))
    assert _RecordingSquidly.last_kwargs["model_folder"] == str(other)


def test_run_squidly_step_option_missing_path_omitted(monkeypatch, tmp_path):
    _run(monkeypatch, tmp_path,
         {"enabled": True, "model_folder": str(tmp_path / "nope")}, None)
    assert _RecordingSquidly.last_kwargs["model_folder"] is None


def _make_shared_weights(tmp_path):
    """Weights dir with a sibling shared torch_home ESM2 checkpoint."""
    weights = tmp_path / "weights"
    weights.mkdir()
    shared = tmp_path / "torch_home" / "hub" / "checkpoints"
    shared.mkdir(parents=True)
    esm = shared / "esm2_t36_3B_UR50D.pt"
    esm.write_bytes(b"shared-esm2-checkpoint")
    return weights, esm


def test_seed_shared_esm_checkpoints_symlinks_into_torch_home(
    monkeypatch, tmp_path
):
    from structurezyme.steps.squidly_step import Squidly

    weights, esm = _make_shared_weights(tmp_path)
    torch_home = tmp_path / "torch_home_target"
    monkeypatch.setenv("TORCH_HOME", str(torch_home))

    Squidly(model_folder=str(weights))._seed_shared_esm_checkpoints()

    target = torch_home / "hub" / "checkpoints" / "esm2_t36_3B_UR50D.pt"
    assert target.is_symlink()
    assert target.resolve() == esm


def test_seed_shared_esm_checkpoints_does_not_overwrite_existing(
    monkeypatch, tmp_path
):
    from structurezyme.steps.squidly_step import Squidly

    weights, _ = _make_shared_weights(tmp_path)
    torch_home = tmp_path / "torch_home_target"
    monkeypatch.setenv("TORCH_HOME", str(torch_home))
    target = torch_home / "hub" / "checkpoints" / "esm2_t36_3B_UR50D.pt"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"already-here")

    Squidly(model_folder=str(weights))._seed_shared_esm_checkpoints()

    assert not target.is_symlink()
    assert target.read_bytes() == b"already-here"


def test_seed_shared_esm_checkpoints_noop_without_shared_dir(
    monkeypatch, tmp_path
):
    from structurezyme.steps.squidly_step import Squidly

    weights = tmp_path / "weights"
    weights.mkdir()
    torch_home = tmp_path / "torch_home_target"
    monkeypatch.setenv("TORCH_HOME", str(torch_home))

    Squidly(model_folder=str(weights))._seed_shared_esm_checkpoints()

    assert not (torch_home / "hub" / "checkpoints").exists()


def test_seed_shared_esm_checkpoints_noop_without_model_folder(
    monkeypatch, tmp_path
):
    from structurezyme.steps.squidly_step import Squidly

    torch_home = tmp_path / "torch_home_target"
    monkeypatch.setenv("TORCH_HOME", str(torch_home))

    Squidly()._seed_shared_esm_checkpoints()

    assert not (torch_home / "hub" / "checkpoints").exists()
