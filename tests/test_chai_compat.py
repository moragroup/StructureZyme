"""Regression tests for structurezyme.utils.chai_compat.

chai_lab 0.6.1 resolves CHAI_DOWNLOADS_DIR at import time (so an enzymetk
import that happens before the pipeline exports the env var binds the
weights dir to <site-packages>/downloads), and its
RefConformerGenerator.generate sets ETKDGv3().useChirality, removed in
rdkit >= 2024.09, which silently drops every ligand chain. These tests pin
both workarounds.
"""

import os
from pathlib import Path

import pytest

from structurezyme.utils.chai_compat import (
    configure_chai_downloads_dir,
    configure_chai_runtime,
    patch_chai_rdkit_compat,
)

SHARED_CHAI_ASSETS = Path("/mnt/labs/data/mora/models/chai/0.6.1")


@pytest.fixture
def restore_chai_module_paths():
    """configure_chai_downloads_dir rebinds chai_lab module attributes and
    the process env; restore both so other tests see the pre-test state."""
    import chai_lab.utils.paths as paths_mod
    import chai_lab.data.dataset.embeddings.esm as esm_mod
    saved = (
        paths_mod.downloads_path,
        paths_mod.cached_conformers.path,
        esm_mod.downloads_path,
        esm_mod.esm_cache_folder,
        os.environ.get("CHAI_DOWNLOADS_DIR"),
    )
    yield
    paths_mod.downloads_path = saved[0]
    paths_mod.cached_conformers.path = saved[1]
    esm_mod.downloads_path = saved[2]
    esm_mod.esm_cache_folder = saved[3]
    if saved[4] is None:
        os.environ.pop("CHAI_DOWNLOADS_DIR", None)
    else:
        os.environ["CHAI_DOWNLOADS_DIR"] = saved[4]


def _imported_paths():
    import chai_lab.utils.paths as paths_mod
    import chai_lab.data.dataset.embeddings.esm as esm_mod
    return paths_mod, esm_mod


def test_configure_rebinds_already_imported_chai_modules(
        tmp_path, monkeypatch, restore_chai_module_paths):
    monkeypatch.delenv("CHAI_DOWNLOADS_DIR", raising=False)
    paths_mod, esm_mod = _imported_paths()

    effective = configure_chai_downloads_dir(tmp_path)

    assert effective == tmp_path
    assert os.environ["CHAI_DOWNLOADS_DIR"] == str(tmp_path)
    assert paths_mod.downloads_path == tmp_path
    assert paths_mod.cached_conformers.path == tmp_path / "conformers_v1.apkl"
    assert esm_mod.downloads_path == tmp_path
    assert esm_mod.esm_cache_folder == tmp_path / "esm"

    effective_again = configure_chai_downloads_dir(tmp_path)
    assert effective_again == tmp_path
    assert paths_mod.cached_conformers.path == tmp_path / "conformers_v1.apkl"


def test_configure_prefers_existing_env_dir(
        tmp_path, monkeypatch, restore_chai_module_paths):
    env_dir = tmp_path / "from_env"
    cfg_dir = tmp_path / "from_config"
    env_dir.mkdir()
    cfg_dir.mkdir()
    monkeypatch.setenv("CHAI_DOWNLOADS_DIR", str(env_dir))

    assert configure_chai_downloads_dir(cfg_dir) == env_dir
    assert os.environ["CHAI_DOWNLOADS_DIR"] == str(env_dir)


def test_configure_never_overwrites_env_pointing_to_missing_dir(
        tmp_path, monkeypatch, restore_chai_module_paths):
    cfg_dir = tmp_path / "from_config"
    cfg_dir.mkdir()
    monkeypatch.setenv("CHAI_DOWNLOADS_DIR", "/nonexistent/chai_weights")

    assert configure_chai_downloads_dir(cfg_dir) is None
    assert os.environ["CHAI_DOWNLOADS_DIR"] == "/nonexistent/chai_weights"


def test_configure_returns_none_for_missing_or_unset_config_dir(
        tmp_path, monkeypatch, restore_chai_module_paths):
    monkeypatch.delenv("CHAI_DOWNLOADS_DIR", raising=False)
    assert configure_chai_downloads_dir(tmp_path / "not_there") is None
    assert "CHAI_DOWNLOADS_DIR" not in os.environ
    assert configure_chai_downloads_dir(None) is None
    assert "CHAI_DOWNLOADS_DIR" not in os.environ


def test_patch_chai_rdkit_compat_restores_ligand_generate():
    from rdkit.Chem import rdDistGeom
    if hasattr(rdDistGeom.ETKDGv3(), "useChirality"):
        pytest.skip("installed rdkit still has ETKDGv3.useChirality; no patch needed")

    assert patch_chai_rdkit_compat() is True
    assert patch_chai_rdkit_compat() is True

    from chai_lab.data.sources.rdkit import RefConformerGenerator
    gen = RefConformerGenerator.__new__(RefConformerGenerator)
    conf = gen.generate("CCOC(=O)C")

    assert len(conf.atom_names) == 6
    assert sorted(conf.atom_names) == ["C1", "C2", "C3", "C4", "O1", "O2"]


@pytest.mark.skipif(
    not (SHARED_CHAI_ASSETS / "conformers_v1.apkl").is_file(),
    reason="shared chai assets (conformers_v1.apkl) not present on this host",
)
def test_configure_chai_runtime_yields_two_tokenized_chains(
        tmp_path, monkeypatch, restore_chai_module_paths):
    monkeypatch.setenv("CHAI_DOWNLOADS_DIR", str(SHARED_CHAI_ASSETS))
    configure_chai_runtime(SHARED_CHAI_ASSETS)

    from chai_lab.data.parsing.structure.entity_type import EntityType
    from chai_lab.data.dataset.inference_dataset import (
        load_chains_from_raw,
        read_inputs,
    )

    fasta = tmp_path / "two_chain.fasta"
    fasta.write_text(">protein|test\nACDEFGHIK\n>ligand|sub\nCCOC(=O)C\n")
    inputs = read_inputs(fasta)
    assert len(inputs) == 2

    chains = load_chains_from_raw(inputs)
    assert len(chains) == 2, (
        "the ligand chain was silently dropped: chai_lab's generate() "
        "raised the rdkit useChirality AttributeError inside the tokenizer"
    )
    entity_types = {chain.entity_data.entity_type for chain in chains}
    assert EntityType.PROTEIN in entity_types
    assert EntityType.LIGAND in entity_types
