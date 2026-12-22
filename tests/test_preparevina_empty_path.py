"""PrepareVina empty vina_dir regression tests.

When vina docking was skipped or failed for a row, ``vina_structure_path``
arrives as NaN/None/"". The old code turned "" into Path(".") — which always
exists and whose stem is "" — and then probed
``Path(".").parent / f"-{ligand}.pdb"``, logging::

    Error processing .: [Errno 2] No such file or directory: '-ethyl_acetate.pdb'

The fix skips such rows with a clean info message and appends None.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from structurezyme.steps.preparevina_step import PrepareVina


def _df_with_paths(paths):
    return pd.DataFrame(
        {
            "Entry": [f"E{i}" for i in range(len(paths))],
            "vina_dir": paths,
            "substrate_name": ["ethyl_acetate"] * len(paths),
        }
    )


def test_prepare_vina_skips_missing_vina_paths_cleanly(tmp_path, caplog):
    out_dir = tmp_path / "prepared"
    step = PrepareVina("vina_dir", "substrate_name", str(out_dir))
    df = _df_with_paths([None, pd.NA, np.nan, ""])

    with caplog.at_level(logging.DEBUG, logger="structurezyme.steps.preparevina_step"):
        out = step.execute(df)

    # Every empty row maps to None in the output column, and the DataFrame
    # rows themselves survive.
    assert list(out["vina_files_for_superimposition"]) == [None] * 4
    assert list(out["Entry"]) == ["E0", "E1", "E2", "E3"]


def test_prepare_vina_does_not_log_error_or_probe_dot_dir(tmp_path, caplog):
    out_dir = tmp_path / "prepared"
    step = PrepareVina("vina_dir", "substrate_name", str(out_dir))
    df = _df_with_paths([None, pd.NA, np.nan, ""])

    with caplog.at_level(logging.DEBUG, logger="structurezyme.steps.preparevina_step"):
        step.execute(df)

    errors = [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert not errors, [r.getMessage() for r in errors]
    assert not any("Error processing" in r.getMessage() for r in caplog.records)

    # No "-<ligand>.pdb" file was ever probed/created next to the current
    # directory (the old bug resolved ligand paths against Path(".").parent).
    stray = [p.name for p in tmp_path.glob("**/*-ethyl_acetate*")]
    assert not stray, stray
    assert not (tmp_path / "-ethyl_acetate.pdb").exists()


def test_prepare_vina_skips_directory_paths(tmp_path, caplog):
    out_dir = tmp_path / "prepared"
    a_dir = tmp_path / "some_dir"
    a_dir.mkdir()
    step = PrepareVina("vina_dir", "substrate_name", str(out_dir))
    df = _df_with_paths([str(a_dir)])

    with caplog.at_level(logging.DEBUG, logger="structurezyme.steps.preparevina_step"):
        out = step.execute(df)

    assert list(out["vina_files_for_superimposition"]) == [None]
    assert any("not found" in r.getMessage() for r in caplog.records)


def test_prepare_vina_still_processes_real_files(tmp_path):
    out_dir = tmp_path / "prepared"
    protein = tmp_path / "E0_vina.pdb"
    protein.write_text(
        "ATOM      1  N   SER A   3       0.000   0.000   0.000  1.00  0.00           N\n"
        "END\n"
    )
    ligand = tmp_path / "E0_vina-ethyl_acetate.pdb"
    ligand.write_text(
        "REMARK dummy ligand\n"
        "HETATM    1  C1  LIG B   1       9.000   0.000   0.000  1.00  0.00           C\n"
        "ENDMDL\n"
        "REMARK trailing\n"
        "HETATM    2  C2  LIG B   1      10.400   0.000   0.000  1.00  0.00           C\n"
        "ENDMDL\n"
        "END\n"
    )
    step = PrepareVina("vina_dir", "substrate_name", str(out_dir))
    df = _df_with_paths([str(protein)])
    out = step.execute(df)

    files = out.loc[0, "vina_files_for_superimposition"]
    assert isinstance(files, list) and len(files) == 2, files
    for f in files:
        assert str(out_dir) in str(f)
