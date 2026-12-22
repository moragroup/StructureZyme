"""Runtime compatibility shims for chai_lab 0.6.1.

Two import-order hazards break chai_lab 0.6.1 in the shared env and are
patched here:

1. ``chai_lab.utils.paths`` (and
   ``chai_lab.data.dataset.embeddings.esm``) resolve
   ``CHAI_DOWNLOADS_DIR`` **once at import time**. Any module that imports
   ``chai_lab`` before the pipeline exports the env var binds the weights
   dir to ``<site-packages>/downloads`` (``import enzymetk`` during the
   squidly step does exactly that). ``configure_chai_downloads_dir`` rebinds
   the already-imported modules in place so a late export still takes
   effect without requiring a fresh interpreter.

2. chai_lab 0.6.1's ``RefConformerGenerator.generate`` sets
   ``ETKDGv3().useChirality`` and ``ETKDGv3().maxAttempts``, attributes that
   no longer exist in rdkit >= 2024.09 (``useChirality`` was renamed
   ``enforceChirality``; ``maxAttempts`` became ``maxIterations``). The
   resulting ``AttributeError`` is swallowed by chai's tokenizer, which
   silently drops every ligand chain. ``patch_chai_rdkit_compat`` swaps in
   an equivalent ``generate`` that sets whichever attributes the installed
   rdkit provides.
"""

import logging
import os
import sys
from collections import defaultdict
from pathlib import Path

logger = logging.getLogger(__name__)


def configure_chai_downloads_dir(
    chai_downloads_dir: str | Path | None,
    override_env: bool = False,
) -> Path | None:
    """Point chai_lab's downloads paths at ``chai_downloads_dir``.

    Resolution order: an existing ``CHAI_DOWNLOADS_DIR`` env value that is a
    real directory always wins (a user-set variable is never overwritten);
    otherwise the configured dir is used and exported to the environment.

    If ``chai_lab`` modules are already imported, their module-level
    ``downloads_path`` / cache attributes are rebound in place, because
    chai_lab resolves the env var only at import time.

    Returns the effective directory, or ``None`` when neither the env var
    nor the configured path names an existing directory.
    """
    env_value = os.environ.get("CHAI_DOWNLOADS_DIR", "")
    if not override_env and env_value:
        if not os.path.isdir(env_value):
            return None
        effective_dir = Path(env_value)
    elif chai_downloads_dir and os.path.isdir(str(chai_downloads_dir)):
        effective_dir = Path(str(chai_downloads_dir))
        os.environ["CHAI_DOWNLOADS_DIR"] = str(effective_dir)
    else:
        return None

    paths_mod = sys.modules.get("chai_lab.utils.paths")
    if paths_mod is None and "chai_lab" in sys.modules:
        from chai_lab.utils import paths as paths_mod
    if paths_mod is not None:
        paths_mod.downloads_path = effective_dir
        paths_mod.cached_conformers.path = effective_dir.joinpath(
            "conformers_v1.apkl")

    esm_mod = sys.modules.get("chai_lab.data.dataset.embeddings.esm")
    if esm_mod is not None:
        esm_mod.downloads_path = effective_dir
        esm_mod.esm_cache_folder = effective_dir.joinpath("esm")

    return effective_dir


def patch_chai_rdkit_compat() -> bool:
    """Patch ``RefConformerGenerator.generate`` for rdkit >= 2024.09.

    Returns ``True`` if the patch is (or already was) applied, ``False`` if
    it is unnecessary (old rdkit still has ``useChirality``) or chai_lab is
    not installed.
    """
    try:
        from rdkit import Chem
        from rdkit.Chem import rdDistGeom, rdmolops
        from chai_lab.data.sources import rdkit as chai_rdkit
    except ImportError:
        return False

    if hasattr(rdDistGeom.ETKDGv3(), "useChirality"):
        return False
    if getattr(chai_rdkit.RefConformerGenerator,
               "_structurezyme_rdkit_patched", False):
        return True

    def generate(self, smiles: str):
        mol = Chem.MolFromSmiles(smiles)
        assert mol is not None, f"Invalid smiles {smiles}"

        mol_with_hs = Chem.AddHs(mol)

        params = rdDistGeom.ETKDGv3()
        params.useSmallRingTorsions = True
        params.randomSeed = 123
        if hasattr(params, "useChirality"):
            params.useChirality = True
        elif hasattr(params, "enforceChirality"):
            params.enforceChirality = True
        if hasattr(params, "maxAttempts"):
            params.maxAttempts = 10_000
        elif hasattr(params, "maxIterations"):
            params.maxIterations = 10_000
        params.useRandomCoords = True

        rdDistGeom.EmbedMultipleConfs(mol_with_hs, numConfs=1, params=params)
        rdmolops.RemoveHs(mol_with_hs)

        element_counter: dict = defaultdict(int)
        for atom in mol_with_hs.GetAtoms():
            elem = atom.GetSymbol()
            element_counter[elem] += 1
            atom.SetProp("name", elem + str(element_counter[elem]))

        retval = self._load_ref_conformer_from_rdkit(mol_with_hs)
        retval.atom_names = [a.upper() for a in retval.atom_names]
        return retval

    chai_rdkit.RefConformerGenerator.generate = generate
    chai_rdkit.RefConformerGenerator._structurezyme_rdkit_patched = True
    logger.info(
        "Patched chai_lab RefConformerGenerator.generate for rdkit >= 2024.09 "
        "(ETKDGv3.useChirality -> enforceChirality)")
    return True


def configure_chai_runtime(chai_downloads_dir: str | Path | None = None) -> None:
    """Configure the chai_lab runtime for a pipeline step.

    The env var is exported first so the chai_lab import performed by the
    rdkit-compat patch already sees it; a second call rebinds any chai_lab
    submodules that the patch import pulled in.
    """
    configure_chai_downloads_dir(chai_downloads_dir)
    patch_chai_rdkit_compat()
    configure_chai_downloads_dir(chai_downloads_dir)
