"""FastRelax multi-substrate (together mode) ligand handling tests.

In together mode, ``substrate_smiles`` packs several SMILES joined by
``.`` (the packing ``iter_substrates`` expands). The old FastRelax treated
the packed string as ONE ligand: ``canonical_smiles("s1.s2")`` produced a
two-fragment "molecule", whose params heavy-atom count matched no single
ligand chain, so every together-mode pose failed chain assignment. Boltz
together-mode co-docking ALSO writes substrate #1 into ``cofactor_smiles``,
which used to mint a redundant Z-code no pose chain could ever match.

New behavior under test:
- ``_register_ligands`` unpacks packed substrate SMILES into individual
  registrations (X01, X02, ...),
- a cofactor duplicating one of the row's substrates reuses that
  substrate's X-code instead of minting a Z-code,
- ``_prepare_pdb_for_pose`` matches every HETATM chain against the row's
  full expected ligand list (two distinct ligands, or ligand + duplicate).
"""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from structurezyme.steps.fastrelax_step import FastRelax
from structurezyme.utils.ligand_params import canonical_smiles

ETHANOL = "CCO"
PYRIDINE = "c1ccncc1"


def _embed_atoms(smiles: str, offset: tuple[float, float, float]):
    """3D coordinates for every atom (incl. explicit H) of `smiles`."""
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(mol, randomSeed=11)
    conf = mol.GetConformer()
    out = []
    for i, atom in enumerate(mol.GetAtoms()):
        p = conf.GetAtomPosition(i)
        out.append(
            (
                atom.GetSymbol(),
                p.x + offset[0],
                p.y + offset[1],
                p.z + offset[2],
            )
        )
    return out


def _write_pose_pdb(
    path: Path,
    chains: dict[str, tuple[str, list[tuple]]],
) -> Path:
    """Write a mini pose PDB: protein ATOM lines in chain A plus one
    HETATM ligand (LIG resname) per entry of `chains`."""
    lines = [
        "ATOM      1  N   SER A   3       0.000   0.000   0.000  1.00  0.00           N",
        "ATOM      2  CA  SER A   3       1.500   0.000   0.000  1.00  0.00           C",
        "ATOM      3  O   SER A   3       2.500   0.000   0.000  1.00  0.00           O",
    ]
    serial = 4
    for chain, (_resname, atoms) in chains.items():
        for i, (element, x, y, z) in enumerate(atoms, start=1):
            name = f"{element}{i}"
            lines.append(
                f"HETATM{serial:5d} {name:<4s} LIG {chain}   1    "
                f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {element:>2s}"
            )
            serial += 1
    lines.append("END")
    path.write_text("\n".join(lines) + "\n")
    return path


def _resnames_by_chain(pdb_text: str) -> dict[str, set[str]]:
    """Map each HETATM chain ID to the set of residue names it carries."""
    out: dict[str, set[str]] = {}
    for line in pdb_text.splitlines():
        if line.startswith("HETATM"):
            out.setdefault(line[21], set()).add(line[17:20].strip())
    return out


def _make_df(substrate: str, cofactor):
    return pd.DataFrame(
        {
            "Entry": ["E"],
            "substrate_smiles": [substrate],
            "cofactor_smiles": [cofactor],
            "chai_files_for_superimposition": [[]],
            "boltz_files_for_superimposition": [[]],
            "vina_files_for_superimposition": [[]],
        }
    )


def test_register_ligands_unpacks_packed_substrate_smiles(tmp_path):
    fr = FastRelax(output_dir=str(tmp_path))
    fr._register_ligands(_make_df(f"{ETHANOL}.{PYRIDINE}", None))
    assert list(sorted(fr._substrate_resnames.values())) == ["X01", "X02"]
    assert canonical_smiles(ETHANOL) in fr._substrate_resnames
    assert canonical_smiles(PYRIDINE) in fr._substrate_resnames
    # Each substrate got its OWN params file (not one combined 2-fragment one).
    assert len(fr._ligand_params) == 2


def test_register_ligands_rejects_empty_packed_fragment(tmp_path):
    fr = FastRelax(output_dir=str(tmp_path))
    with pytest.raises(ValueError, match="substrate SMILES"):
        fr._register_ligands(_make_df("", None))


def test_register_ligands_dedupes_cofactor_against_substrate(tmp_path):
    """Boltz together-mode rows carry substrate #1 in cofactor_smiles; the
    cofactor must reuse the substrate's X-code, not mint a Z-code."""
    fr = FastRelax(output_dir=str(tmp_path))
    fr._register_ligands(_make_df(f"{ETHANOL}.{PYRIDINE}", PYRIDINE))
    sub_codes = fr._substrate_resnames
    cof_codes = fr._cofactor_resnames
    assert cof_codes[canonical_smiles(PYRIDINE)] == sub_codes[canonical_smiles(PYRIDINE)]
    assert "Z01" not in cof_codes.values()
    assert len(fr._ligand_params) == 2


def test_prepare_pdb_for_pose_two_substrates_chai_style(tmp_path, caplog):
    """Chai together pose: two ligand chains, cofactor_smiles=None."""
    fr = FastRelax(output_dir=str(tmp_path))
    fr._register_ligands(_make_df(f"{ETHANOL}.{PYRIDINE}", None))

    pose = _write_pose_pdb(
        tmp_path / "E_model_0_chai.pdb",
        {
            "B": ("LIG", _embed_atoms(ETHANOL, (10.0, 0.0, 0.0))),
            "C": ("LIG", _embed_atoms(PYRIDINE, (20.0, 0.0, 0.0))),
        },
    )

    with caplog.at_level(logging.WARNING):
        prepared, sub_resname, cof_resname = fr._prepare_pdb_for_pose(
            str(pose), f"{ETHANOL}.{PYRIDINE}", None
        )

    text = prepared.read_text()
    by_chain = _resnames_by_chain(text)
    assert by_chain["B"] == {"X01"}
    assert by_chain["C"] == {"X02"}
    assert sub_resname == "X01"
    assert cof_resname is None
    # No ambiguity: distinct heavy-atom counts (3 vs 6) resolve the chains.
    assert not any("share the heavy-atom count" in r.getMessage() for r in caplog.records)


def test_prepare_pdb_for_pose_two_substrates_boltz_style(tmp_path, caplog):
    """Boltz together pose: packed substrate + substrate #1 duplicated into
    cofactor_smiles. Both chains must still map to the right X-codes."""
    fr = FastRelax(output_dir=str(tmp_path))
    fr._register_ligands(_make_df(f"{ETHANOL}.{PYRIDINE}", PYRIDINE))

    pose = _write_pose_pdb(
        tmp_path / "E_model_0_boltz.pdb",
        {
            "B": ("LIG", _embed_atoms(ETHANOL, (10.0, 0.0, 0.0))),
            "C": ("LIG", _embed_atoms(PYRIDINE, (20.0, 0.0, 0.0))),
        },
    )

    prepared, sub_resname, cof_resname = fr._prepare_pdb_for_pose(
        str(pose), f"{ETHANOL}.{PYRIDINE}", PYRIDINE
    )

    by_chain = _resnames_by_chain(prepared.read_text())
    assert by_chain["B"] == {"X01"}
    assert by_chain["C"] == {"X02"}
    # The cofactor entry (a duplicate of substrate #1) reuses its X-code.
    assert sub_resname == "X01"
    assert cof_resname == "X02"


def test_prepare_pdb_for_pose_single_substrate_plus_cofactor(tmp_path):
    """The pre-together contract must keep working: one substrate, one
    genuine cofactor, distinct resname families X01/Z01."""
    fr = FastRelax(output_dir=str(tmp_path))
    fr._register_ligands(_make_df(ETHANOL, PYRIDINE))

    pose = _write_pose_pdb(
        tmp_path / "E_model_0_chai.pdb",
        {
            "B": ("LIG", _embed_atoms(ETHANOL, (10.0, 0.0, 0.0))),
            "C": ("LIG", _embed_atoms(PYRIDINE, (20.0, 0.0, 0.0))),
        },
    )

    prepared, sub_resname, cof_resname = fr._prepare_pdb_for_pose(
        str(pose), ETHANOL, PYRIDINE
    )
    by_chain = _resnames_by_chain(prepared.read_text())
    assert by_chain["B"] == {"X01"}
    assert by_chain["C"] == {"Z01"}
    assert sub_resname == "X01"
    assert cof_resname == "Z01"


def test_prepare_pdb_for_pose_tie_is_deterministic_and_warned(tmp_path, caplog):
    """Two distinct ligands with IDENTICAL heavy-atom counts cannot be told
    apart by count; the assignment must be deterministic (sorted chain order
    -> sorted expected order) and clearly warned."""
    other_six = "CCCCCC"  # hexane: 6 heavy atoms, same as pyridine
    fr = FastRelax(output_dir=str(tmp_path))
    fr._register_ligands(_make_df(f"{PYRIDINE}.{other_six}", None))

    pose = _write_pose_pdb(
        tmp_path / "E_model_0_chai.pdb",
        {
            "B": ("LIG", _embed_atoms(PYRIDINE, (10.0, 0.0, 0.0))),
            "C": ("LIG", _embed_atoms(other_six, (20.0, 0.0, 0.0))),
        },
    )

    with caplog.at_level(logging.WARNING):
        prepared, sub_resname, _cof = fr._prepare_pdb_for_pose(
            str(pose), f"{PYRIDINE}.{other_six}", None
        )

    assert any("share the heavy-atom count" in r.getMessage() for r in caplog.records)
    by_chain = _resnames_by_chain(prepared.read_text())
    assert by_chain["B"] == {"X01"}
    assert by_chain["C"] == {"X02"}


def test_prepare_pdb_for_pose_two_copies_of_one_substrate(tmp_path):
    """Two pose chains carrying the SAME substrate (duplicate ligand) both
    map to that substrate's single X-code -- no rejection, no ambiguity."""
    fr = FastRelax(output_dir=str(tmp_path))
    fr._register_ligands(_make_df(ETHANOL, None))

    pose = _write_pose_pdb(
        tmp_path / "E_model_0_chai.pdb",
        {
            "B": ("LIG", _embed_atoms(ETHANOL, (10.0, 0.0, 0.0))),
            "C": ("LIG", _embed_atoms(ETHANOL, (20.0, 0.0, 0.0))),
        },
    )

    prepared, sub_resname, cof_resname = fr._prepare_pdb_for_pose(
        str(pose), ETHANOL, None
    )
    by_chain = _resnames_by_chain(prepared.read_text())
    assert by_chain["B"] == {"X01"}
    assert by_chain["C"] == {"X01"}
    assert sub_resname == "X01"
    assert cof_resname is None


def test_prepare_pdb_for_pose_handles_nan_cofactor_smiles(tmp_path):
    """Empty CSV cells in `cofactor_smiles` yield float('nan') (truthy);
    `_expected_ligands` and `_prepare_pdb_for_pose` must treat NaN/pd.NA/""
    as absent rather than passing float('nan') to RDKit."""
    fr = FastRelax(output_dir=str(tmp_path))
    fr._register_ligands(_make_df(ETHANOL, float("nan")))

    pose = _write_pose_pdb(
        tmp_path / "nan_cofactor_pose.pdb",
        {"B": ("LIG", _embed_atoms(ETHANOL, (10.0, 0.0, 0.0)))},
    )

    for missing in (float("nan"), pd.NA, "", "   "):
        prepared, sub_resname, cof_resname = fr._prepare_pdb_for_pose(
            str(pose), ETHANOL, missing
        )
        by_chain = _resnames_by_chain(prepared.read_text())
        assert by_chain["B"] == {"X01"}
        assert sub_resname == "X01"
        assert cof_resname is None

