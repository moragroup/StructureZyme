"""LigandRMSD must skip superimposed PDB pairs with fewer than 2 matching ligands.

A superimposed PDB pair (e.g. `chai_0__boltz_0.pdb`) normally contains one
copy of the substrate ligand per docked tool. When a structure supplies only
one HETATM ligand chain, the old code indexed `filtered_ligands[1]` and
crashed the whole pipeline step with `IndexError` (smoke run 357645). The
step must instead log a warning and skip that pair, so the remaining entries
still get their RMSD values.
"""

import logging

import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem

import structurezyme.steps.computeligandRMSD_step as mod


def _conformer(smiles, seed):
    m = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(m, randomSeed=seed)
    return m


def test_single_matching_ligand_pair_is_skipped_not_crash(tmp_path, monkeypatch, caplog):
    entry = tmp_path / "P1"
    entry.mkdir()
    (entry / "chai_0__boltz_0.pdb").write_text("dummy")

    df = pd.DataFrame({"Entry": ["P1"], "substrate_smiles": ["CCO"]})

    chain_to_mol = {
        "A": _conformer("CCO", seed=1),
    }
    monkeypatch.setattr(mod, "get_hetatm_chain_ids", lambda p: ["A"], raising=True)
    monkeypatch.setattr(mod, "extract_chain_as_rdkit_mol",
                        lambda p, cid, sanitize=False: chain_to_mol[cid],
                        raising=True)

    step = mod.LigandRMSD(input_dir=str(tmp_path), output_dir=str(tmp_path / "out"))

    with caplog.at_level(logging.WARNING, logger=mod.logger.name):
        rmsd_df, _ = step.execute(df)

    assert len(rmsd_df) == 0
    assert any(
        "Expected 2 matching ligands" in rec.message
        and "chai_0__boltz_0.pdb" in rec.message
        for rec in caplog.records
    )


def test_two_matching_ligands_still_produce_rmsd(tmp_path, monkeypatch):
    """Guard must not over-trigger: a pair with 2 matching ligands still works."""
    entry = tmp_path / "P1"
    entry.mkdir()
    (entry / "chai_0__boltz_0.pdb").write_text("dummy")

    df = pd.DataFrame({"Entry": ["P1"], "substrate_smiles": ["CCO"]})

    chain_to_mol = {
        "A": _conformer("CCO", seed=1),
        "B": _conformer("CCO", seed=99),
    }
    monkeypatch.setattr(mod, "get_hetatm_chain_ids",
                        lambda p: ["A", "B"], raising=True)
    monkeypatch.setattr(mod, "extract_chain_as_rdkit_mol",
                        lambda p, cid, sanitize=False: chain_to_mol[cid],
                        raising=True)

    step = mod.LigandRMSD(input_dir=str(tmp_path), output_dir=str(tmp_path / "out"))
    rmsd_df, _ = step.execute(df)

    assert len(rmsd_df) == 1
    rmsd = rmsd_df["ligand_rmsd"].iloc[0]
    assert not pd.isna(rmsd) and rmsd >= 0.0
