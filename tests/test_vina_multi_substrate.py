# tests/test_vina_multi_substrate.py
"""Together-mode multi-substrate vina skipping must be PER-ROW.

Vina docks a single ligand, so multi-substrate rows (packed
``substrate_smiles`` like ``CCO.O``) cannot be vina-docked. The old
behavior skipped vina for the ENTIRE DataFrame as soon as ANY row was
multi-substrate, silently losing vina poses for perfectly dockable
single-substrate rows in mixed frames. The new behavior:

- multi-substrate rows rejoin the frame with ``vina_dir = pd.NA`` (same
  treatment as residue-less rows),
- single-substrate rows in a mixed frame are still docked,
- the whole invocation is skipped only when EVERY row is multi-substrate.
"""
from __future__ import annotations

import types

import pandas as pd

import structurezyme.step_runners as sr
from structurezyme.step_runners import _together_multi_substrate_mask


class _FakeLayout:
    def __init__(self, root):
        self.root = root


class _FakeRuntime:
    num_threads = 1


class _FakeConfig:
    def __init__(self, opts, mode):
        self._opts = opts
        self.multi_substrate_mode = mode
        self.runtime = _FakeRuntime()

    def step_options(self, name):
        return self._opts


class _Ctx:
    def __init__(self, tmp_path, mode, opts=None):
        self.layout = _FakeLayout(tmp_path)
        self.config = _FakeConfig(opts or {"enabled": True}, mode)

    def input_frames(self, spec):
        return []

    def checkpoint_path(self, name):
        return self.layout.root / f"{name}.pkl"

    def step_dir(self, name):
        d = self.layout.root / name
        d.mkdir(parents=True, exist_ok=True)
        return d


class _Spec:
    name = "vina"
    inputs = []


def test_mask_flags_only_multi_substrate_rows():
    df = pd.DataFrame(
        {
            "Entry": ["P1", "P2"],
            "substrate_smiles": ["CCO", "CCO.c1ccncc1"],
        }
    )
    mask = _together_multi_substrate_mask("together", df)
    assert list(mask) == [False, True]

    assert not _together_multi_substrate_mask("off", df).any()
    assert not _together_multi_substrate_mask("separate", df).any()


def test_all_multi_substrate_dataframe_skips_whole_vina(tmp_path, monkeypatch):
    df = pd.DataFrame({"Entry": ["P1"], "Sequence": ["M"],
                       "substrate_smiles": ["CCO.c1ccncc1"],
                       "catalytic_residues": ["1|2"],
                       "chai_dir": ["/x"], "boltz_dir": ["/y"]})
    monkeypatch.setattr(sr, "_first_input", lambda ctx, spec: df, raising=True)
    monkeypatch.setattr(sr, "_docking_dir", lambda ctx: tmp_path, raising=True)
    out = sr.run_vina(_Ctx(tmp_path, "together"), _Spec())
    assert list(out["Entry"]) == ["P1"]
    assert out["vina_dir"].isna().all()
    # _docking_dir is monkeypatched to tmp_path in this test.
    assert (tmp_path / "vina.pkl").is_file()


def test_mixed_dataframe_docks_single_substrate_rows_only(
    tmp_path, monkeypatch
):
    """A mixed frame (one single-substrate row + one multi-substrate row)
    must dock the single-substrate row and pass the multi-substrate row
    through with vina_dir = NA -- not skip vina entirely.
    """
    from structurezyme.steps import dock_vina_step

    class _FakeVina:
        docked_entries: list = []

        def __init__(self, *args, **kwargs):
            pass

        def __rlshift__(self, df):
            out = df.copy()
            _FakeVina.docked_entries = out["Entry"].tolist()
            out["output_dir"] = ["/vina/" + e for e in out["Entry"]]
            return out

    _FakeVina.docked_entries = []
    monkeypatch.setattr(dock_vina_step, "Vina", _FakeVina)

    frame = pd.DataFrame({
        "Entry": ["single", "multi"],
        "Sequence": ["MKAT", "MKAA"],
        "substrate_smiles": ["CCO", "CCO.c1ccncc1"],
        "substrate_name": ["s1", "s1|s2"],
        "catalytic_residues": ["10|20|30", "10|20|30"],
        "chai_dir": ["/chai/single", "/chai/multi"],
        "boltz_dir": ["/boltz/single", "/boltz/multi"],
    })
    ctx = _Ctx(tmp_path, "together")
    ctx.input_frames = lambda spec: [frame]
    out = sr.run_vina(ctx, _Spec())

    # Only the single-substrate row reached vina.
    assert _FakeVina.docked_entries == ["single"]
    # Both rows survive, the multi-substrate row with vina_dir = NA.
    assert sorted(out["Entry"].tolist()) == ["multi", "single"]
    by = out.set_index("Entry")
    assert by.loc["single", "vina_dir"] == "/vina/single"
    assert pd.isna(by.loc["multi", "vina_dir"])
    assert by.loc["multi", "chai_dir"] == "/chai/multi"
    assert by.loc["multi", "boltz_dir"] == "/boltz/multi"
    assert (tmp_path / "docking" / "vina.pkl").is_file()


def test_mixed_all_skipped_paths_combine(tmp_path, monkeypatch):
    """Residue-less single-substrate rows AND multi-substrate rows must both
    be skipped per-row and rejoin the frame; nobody is docked here because
    the only residue-bearing row is multi-substrate."""
    from structurezyme.steps import dock_vina_step

    class _FakeVina:
        docked_entries: list = []

        def __init__(self, *args, **kwargs):
            pass

        def __rlshift__(self, df):
            out = df.copy()
            _FakeVina.docked_entries = out["Entry"].tolist()
            out["output_dir"] = ["/vina/" + e for e in out["Entry"]]
            return out

    _FakeVina.docked_entries = []
    monkeypatch.setattr(dock_vina_step, "Vina", _FakeVina)

    frame = pd.DataFrame({
        "Entry": ["residueless", "multi"],
        "Sequence": ["MKAT", "MKAA"],
        "substrate_smiles": ["CCO", "CCO.c1ccncc1"],
        "substrate_name": ["s1", "s1|s2"],
        "catalytic_residues": ["", "10|20|30"],
        "chai_dir": ["/chai/r", "/chai/m"],
        "boltz_dir": ["/boltz/r", "/boltz/m"],
    })
    ctx = _Ctx(tmp_path, "together")
    ctx.input_frames = lambda spec: [frame]
    out = sr.run_vina(ctx, _Spec())

    assert _FakeVina.docked_entries == []
    assert sorted(out["Entry"].tolist()) == ["multi", "residueless"]
    assert out["vina_dir"].isna().all()
    assert (tmp_path / "docking" / "vina.pkl").is_file()
