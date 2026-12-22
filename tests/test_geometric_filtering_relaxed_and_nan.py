"""Geometric filtering vs FastRelaxed PDBs and None/NaN column values.

Three verified bugs, seen in smoke_logs/sz_fulldag_smoke_155192.err:158-169:

1. FastRelaxed (Rosetta) PDBs carry explicit ligand hydrogens -- including
   ORPHAN degree-0 H atoms Rosetta can emit far from their parent.
   ``Chem.RemoveHs`` keeps degree-0 hydrogens by default, so they survived
   into ``AllChem.AssignBondOrdersFromTemplate`` and broke/ polluted the
   heavy-atom match ("AssignBondOrdersFromTemplate failed: No matching
   found"). Ligands are also renamed LIG -> X01/Z01 by FastRelax.
2. ``substrate_moiety`` / ``cofactor_smiles`` arriving as None/NaN/pd.NA
   reached RDKit C++ as None and died with
   "No registered converter ... from NoneType", wiping the whole row's
   metrics instead of falling back to the whole-ligand centroid.
3. ``EsteraseGeometricFiltering`` had no multi-substrate (together-mode)
   support and hardcoded the 'LIG' residue name, so FastRelaxed (X01)
   ligands extracted nothing at all.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

import structurezyme.steps.geometric_filtering_cofactor_MCS as mcs_mod
import structurezyme.steps.geometric_filtering_cofactor as cof_mod
import structurezyme.steps.geometric_filtering_esterase as est_mod
from structurezyme.steps.geometric_filtering_cofactor_MCS import (
    GeneralGeometricFiltering,
    assign_bond_orders_from_smiles,
    moiety_centroid_with_fallbacks,
    strip_explicit_hydrogens,
)
from structurezyme.steps.geometric_filtering_cofactor import (
    GeneralGeometricFiltering as CofactorGeneralGeometricFiltering,
)
from structurezyme.steps.geometric_filtering_esterase import (
    EsteraseGeometricFiltering,
)
from structurezyme.utils.helpers import extract_chain_as_rdkit_mol

ETHYL_ACETATE = "CCOC(C)=O"
ETHANOL = "CCO"
PYRIDINE = "c1ccncc1"

_SER_ATOMS = [
    ("N", 0.0, 0.0, 0.0),
    ("CA", 1.46, 0.38, 0.0),
    ("CB", 1.95, -0.85, 1.05),
    ("OG", 3.36, -0.66, 1.15),
    ("C", 0.58, 1.42, 1.67),
    ("O", 1.19, 2.05, 2.55),
]


def _embed_atoms(smiles: str, offset=(0.0, 0.0, 0.0), orphan_h=False):
    """(element, x, y, z) per atom of `smiles`, explicit Hs included; an
    optional orphan H far away mimics the Rosetta relaxed-PDB artifact."""
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(mol, randomSeed=13)
    conf = mol.GetConformer()
    out = []
    for i, atom in enumerate(mol.GetAtoms()):
        p = conf.GetAtomPosition(i)
        out.append((atom.GetSymbol(), p.x + offset[0], p.y + offset[1],
                    p.z + offset[2]))
    if orphan_h:
        out.append(("H", 50.0 + offset[0], 50.0, 50.0))
    return out


def _write_pdb(path: Path, ligands: dict[str, tuple[str, list[tuple]]]) -> Path:
    """Mini pose PDB: one SER residue (chain A) + HETATM ligand chains.

    `ligands` maps chain -> (resname, [(element, x, y, z), ...])."""
    lines = []
    for i, (name, x, y, z) in enumerate(_SER_ATOMS, start=1):
        lines.append(
            f"ATOM  {i:5d} {name:<4s} SER A   3"
            f"    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          "
            f"{name[0]:>2s}"
        )
    serial = len(_SER_ATOMS) + 1
    for chain, (resname, atoms) in ligands.items():
        for i, (element, x, y, z) in enumerate(atoms, start=1):
            atom_name = f"{element}{i}"
            lines.append(
                f"HETATM{serial:5d} {atom_name:<4s} {resname:>3s} {chain}   1"
                f"    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          "
                f"{element:>2s}"
            )
            serial += 1
    lines.append("END")
    path.write_text("\n".join(lines) + "\n")
    return path


@pytest.fixture
def relaxed_pose(tmp_path):
    """A FastRelaxed-style pose: X01-renamed ethyl acetate with explicit
    hydrogens AND an orphan degree-0 hydrogen (the real Rosetta artifact)."""
    prepared = tmp_path / "prepared"
    prepared.mkdir()
    _write_pdb(
        prepared / "pose_relaxed.pdb",
        {"B": ("X01", _embed_atoms(ETHYL_ACETATE, offset=(10.0, 0.0, 0.0),
                                   orphan_h=True))},
    )
    return prepared


# --- 1) explicit hydrogens (incl. orphan) on FastRelaxed ligands -----------


def test_strip_explicit_hydrogens_removes_orphan_hydrogens(relaxed_pose):
    mol = extract_chain_as_rdkit_mol(
        relaxed_pose / "pose_relaxed.pdb", "B", sanitize=False
    )
    # The orphan H really is degree 0, and Chem.RemoveHs really keeps it.
    degrees = {
        a.GetIdx(): a.GetDegree()
        for a in mol.GetAtoms() if a.GetAtomicNum() == 1
    }
    assert any(d == 0 for d in degrees.values()), degrees
    rdkit_removed = Chem.RemoveHs(Chem.Mol(mol), sanitize=False)
    # RemoveHs drops the 8 bonded Hs but KEEPS the orphan (15 -> 7 atoms)...
    assert rdkit_removed.GetNumAtoms() == 7
    assert any(a.GetAtomicNum() == 1 for a in rdkit_removed.GetAtoms())
    # ...while strip_explicit_hydrogens removes every H, orphan included
    # (15 -> 6 heavy atoms).
    stripped = strip_explicit_hydrogens(mol)
    assert stripped.GetNumAtoms() == 6
    assert all(a.GetAtomicNum() != 1 for a in stripped.GetAtoms())


def test_assign_bond_orders_survives_relaxed_ligand(relaxed_pose):
    mol = extract_chain_as_rdkit_mol(
        relaxed_pose / "pose_relaxed.pdb", "B", sanitize=False
    )
    assigned = assign_bond_orders_from_smiles(mol, ETHYL_ACETATE)
    # No leftover [H]/[HH] fragment (the orphan H used to survive here and
    # corrupt the whole-ligand centroid), and bond orders are correct.
    assert "[H" not in Chem.MolToSmiles(assigned)
    assert any(b.GetBondType() == Chem.BondType.DOUBLE
               for b in assigned.GetBonds())
    assert Chem.MolToSmiles(assigned) == Chem.MolToSmiles(
        Chem.MolFromSmiles(ETHYL_ACETATE))


def test_assign_bond_orders_handles_none_mol():
    assert assign_bond_orders_from_smiles(None, ETHYL_ACETATE) is None


def test_mcs_filter_analyzes_relaxed_pose_with_missing_moieties(
    relaxed_pose, tmp_path
):
    """End-to-end row: relaxed X01 ligand, substrate_moiety=None,
    cofactor_smiles=NaN. The old code died on the NoneType converter error
    and emitted an all-None row; it must now produce real distances."""
    df = pd.DataFrame([{
        "Entry": "P1",
        "docked_structure": "pose_relaxed",
        "substrate_smiles": ETHYL_ACETATE,
        "cofactor_smiles": np.nan,
        "substrate_moiety": None,
        "cofactor_moiety": np.nan,
        "tool": "chai",
    }])
    out = GeneralGeometricFiltering(
        preparedfiles_dir=str(relaxed_pose), output_dir=str(tmp_path / "out")
    ).execute(df)
    assert out.loc[0, "ligand_moiety_method"] == "whole_ligand"
    assert out.loc[0, "distance_ligand_to_closest_nuc"] is not None
    # No cofactor in the row -> no cofactor column at all (module schema:
    # cofactor keys only appear when a cofactor was analyzed).
    assert "distance_ligand_to_cofactor" not in out.columns


def test_mcs_filter_handles_nan_moiety_variants(relaxed_pose, tmp_path):
    for bad_moiety, bad_cofactor in [
        (float("nan"), float("nan")),
        (pd.NA, pd.NA),
        ("", ""),
    ]:
        df = pd.DataFrame([{
            "Entry": "P1",
            "docked_structure": "pose_relaxed",
            "substrate_smiles": ETHYL_ACETATE,
            "cofactor_smiles": bad_cofactor,
            "substrate_moiety": bad_moiety,
            "cofactor_moiety": bad_moiety,
            "tool": "chai",
        }])
        out = GeneralGeometricFiltering(
            preparedfiles_dir=str(relaxed_pose),
            output_dir=str(tmp_path / "out"),
        ).execute(df)
        assert out.loc[0, "ligand_moiety_method"] == "whole_ligand", bad_moiety
        assert out.loc[0, "distance_ligand_to_closest_nuc"] is not None


def test_moiety_centroid_fallback_on_none_moiety():
    mol = Chem.AddHs(Chem.MolFromSmiles(ETHYL_ACETATE))
    AllChem.EmbedMolecule(mol, randomSeed=1)
    mol = Chem.RemoveHs(mol)
    for bad in (None, float("nan"), pd.NA, ""):
        centroids, method, idx = moiety_centroid_with_fallbacks(
            mol, bad, "ligand", grow_mcs_by_one_bond=True, use_chirality=False
        )
        assert method == "whole_ligand", bad
        assert centroids and centroids[0] is not None
        assert set(idx) == set(range(mol.GetNumAtoms()))


def test_moiety_centroid_fallback_on_none_mol():
    centroids, method, idx = moiety_centroid_with_fallbacks(
        None, "CCO", "ligand", grow_mcs_by_one_bond=True, use_chirality=False
    )
    assert centroids == [None]
    assert method == "whole_ligand"
    assert idx == []


# --- 2) cofactor-flavor filter with missing cofactor/moieties --------------


def test_cofactor_filter_survives_missing_cofactor(relaxed_pose, tmp_path):
    """Rows without a cofactor used to hit a NameError on cofactor_centroid
    and lose ALL metrics; now only the cofactor columns stay empty."""
    df = pd.DataFrame([{
        "Entry": "P1",
        "docked_structure": "pose_relaxed",
        "catalytic_residues": "2",
        "substrate_smiles": ETHYL_ACETATE,
        "cofactor_smiles": None,
        "substrate_moiety": None,
        "cofactor_moiety": None,
        "tool": "chai",
    }])
    out = CofactorGeneralGeometricFiltering(
        preparedfiles_dir=str(relaxed_pose), output_dir=str(tmp_path / "out")
    ).execute(df)
    by_entry = out.iloc[0]
    assert by_entry["distance_ligand_to_catalytic_residues"] is not None
    assert by_entry["distance_ligand_to_closest_nuc"] is not None
    # Cofactor columns are absent entirely for a no-cofactor row.
    assert "distance_cofactor_to_catalytic_residues" not in out.columns
    assert "distance_ligand_to_cofactor" not in out.columns


def test_cofactor_filter_nan_cofactor_is_skipped_not_crashed(
    relaxed_pose, tmp_path
):
    df = pd.DataFrame([{
        "Entry": "P1",
        "docked_structure": "pose_relaxed",
        "catalytic_residues": "2",
        "substrate_smiles": ETHYL_ACETATE,
        "cofactor_smiles": np.nan,
        "substrate_moiety": np.nan,
        "cofactor_moiety": np.nan,
        "tool": "chai",
    }])
    out = CofactorGeneralGeometricFiltering(
        preparedfiles_dir=str(relaxed_pose), output_dir=str(tmp_path / "out")
    ).execute(df)
    assert out.iloc[0]["distance_ligand_to_catalytic_residues"] is not None


def test_cofactor_filter_real_cofactor_still_computed(tmp_path):
    prepared = tmp_path / "prepared"
    prepared.mkdir()
    _write_pdb(
        prepared / "pose2.pdb",
        {
            "B": ("X01", _embed_atoms(ETHANOL, offset=(10.0, 0.0, 0.0))),
            "C": ("Z01", _embed_atoms(PYRIDINE, offset=(20.0, 0.0, 0.0))),
        },
    )
    df = pd.DataFrame([{
        "Entry": "P1",
        "docked_structure": "pose2",
        "catalytic_residues": "2",
        "substrate_smiles": ETHANOL,
        "cofactor_smiles": PYRIDINE,
        "substrate_moiety": None,
        "cofactor_moiety": None,
        "tool": "chai",
    }])
    out = CofactorGeneralGeometricFiltering(
        preparedfiles_dir=str(prepared), output_dir=str(tmp_path / "out")
    ).execute(df)
    row = out.iloc[0]
    assert row["distance_ligand_to_cofactor"] is not None
    assert row["distance_cofactor_to_catalytic_residues"] is not None


# --- 3) esterase filter: X01 resnames, None moieties, together mode --------


def test_esterase_filter_extracts_x01_renamed_ligand(relaxed_pose, tmp_path):
    """FastRelaxed poses rename LIG to X01; the esterase filter's old
    hardcoded 'LIG' selection extracted nothing and failed the row."""
    df = pd.DataFrame([{
        "Entry": "P1",
        "docked_structure": "pose_relaxed",
        "substrate_smiles": ETHYL_ACETATE,
        "substrate_moiety": "[CX3](=O)[OX2]",
    }])
    out = EsteraseGeometricFiltering(
        preparedfiles_dir=str(relaxed_pose), output_dir=str(tmp_path / "out")
    ).execute(df)
    assert out.iloc[0]["distance_ligand_to_closest_nuc"] is not None


def test_esterase_filter_nan_moiety_falls_back_to_whole_ligand(
    relaxed_pose, tmp_path
):
    df = pd.DataFrame([{
        "Entry": "P1",
        "docked_structure": "pose_relaxed",
        "substrate_smiles": ETHYL_ACETATE,
        "substrate_moiety": np.nan,
    }])
    out = EsteraseGeometricFiltering(
        preparedfiles_dir=str(relaxed_pose), output_dir=str(tmp_path / "out")
    ).execute(df)
    assert out.iloc[0]["distance_ligand_to_closest_nuc"] is not None


def test_esterase_filter_together_mode_two_substrates(tmp_path):
    prepared = tmp_path / "prepared"
    prepared.mkdir()
    _write_pdb(
        prepared / "pose2.pdb",
        {
            "B": ("X01", _embed_atoms(ETHANOL, offset=(10.0, 0.0, 0.0))),
            "C": ("X02", _embed_atoms(PYRIDINE, offset=(20.0, 0.0, 0.0))),
        },
    )
    df = pd.DataFrame([{
        "Entry": "P1",
        "docked_structure": "pose2",
        "substrate_smiles": f"{ETHANOL}.{PYRIDINE}",
        "substrate_moiety": "CCO|c1ccncc1",
    }])
    out = EsteraseGeometricFiltering(
        preparedfiles_dir=str(prepared), output_dir=str(tmp_path / "out")
    ).execute(df)
    cols = set(out.columns)
    assert "distance_ligand_to_closest_nuc_s0" in cols
    assert "distance_ligand_to_closest_nuc_s1" in cols
    assert "distance_ligand_to_closest_nuc" not in cols
    assert out.iloc[0]["distance_ligand_to_closest_nuc_s0"] is not None
    assert out.iloc[0]["distance_ligand_to_closest_nuc_s1"] is not None


def test_esterase_filter_single_substrate_keeps_unsuffixed_columns(
    relaxed_pose, tmp_path
):
    df = pd.DataFrame([{
        "Entry": "P1",
        "docked_structure": "pose_relaxed",
        "substrate_smiles": ETHYL_ACETATE,
        "substrate_moiety": "[CX3](=O)[OX2]",
    }])
    out = EsteraseGeometricFiltering(
        preparedfiles_dir=str(relaxed_pose), output_dir=str(tmp_path / "out")
    ).execute(df)
    cols = set(out.columns)
    assert "distance_ligand_to_closest_nuc" in cols
    assert "distance_ligand_to_closest_nuc_s0" not in cols
