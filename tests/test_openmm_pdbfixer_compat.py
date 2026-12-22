"""OpenMM/PDBFixer compatibility regression tests.

Conda's ``openmm==8.3.1`` ships no PyPI ``.dist-info``, so when pip resolves
docko's ``OpenMM>=8.0.0`` requirement it installs the older PyPI OpenMM 8.1.1.
OpenMM 8.1.1's ``Modeller`` lacks ``_loadStandardHydrogenDefinitions``, which
pdbfixer 1.12.0 calls, so Vina receptor preparation dies with::

    AttributeError: type object 'Modeller' has no attribute
    '_loadStandardHydrogenDefinitions'

The fix pins ``openmm==8.3.1`` in the pip section of ``environment.yml``
(after ``docko``, so pip sees the requirement as already satisfied) and adds
``openmm>=8.2`` to ``setup.py``'s ``install_requires``.

The live runtime attribute check is skipped with a clear message when this
suite happens to run inside a not-yet-rebuilt legacy openmm 8.1.1
environment; it FAILS if an openmm >= 8.2 is installed that lacks the
attribute.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")
from packaging.version import InvalidVersion, Version  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_environment_yml() -> dict:
    with open(REPO_ROOT / "environment.yml") as fh:
        return yaml.safe_load(fh)


def _conda_deps(env: dict) -> list:
    return [d for d in env.get("dependencies", []) if isinstance(d, str)]


def _pip_section(env: dict) -> list:
    for entry in env.get("dependencies", []):
        if isinstance(entry, dict) and "pip" in entry:
            return entry["pip"]
    return []


def _pip_index_of(pip_deps: list, pattern: str) -> int:
    for i, dep in enumerate(pip_deps):
        if isinstance(dep, str) and pattern in dep:
            return i
    return -1


def _openmm_min_version(pin: str) -> Version:
    match = re.match(r"\s*openmm\s*(==|>=)\s*([0-9][^\s;]*)", pin)
    assert match, f"unparseable openmm pin: {pin!r}"
    return Version(match.group(2))


def test_environment_yml_pins_openmm_in_pip_after_docko():
    env = _load_environment_yml()

    # conda dependency stays pinned to the known-good version
    assert "openmm==8.3.1" in _conda_deps(env), (
        "conda dependencies must keep openmm==8.3.1 (required by pdbfixer)"
    )

    pip_deps = _pip_section(env)
    docko_idx = _pip_index_of(pip_deps, "docko")
    openmm_idx = _pip_index_of(pip_deps, "openmm")
    assert docko_idx >= 0, "pip section must contain the docko dependency"
    assert openmm_idx >= 0, (
        "pip section must pin openmm so pip does not reinstall the legacy "
        "PyPI OpenMM 8.1.1 behind docko's OpenMM>=8.0.0 requirement"
    )
    assert openmm_idx > docko_idx, (
        "the openmm pin must come AFTER docko in the pip list, mirroring "
        "how pip would resolve docko's OpenMM requirement"
    )
    assert _openmm_min_version(pip_deps[openmm_idx]) >= Version("8.2")


def test_setup_py_requires_openmm_8_2():
    text = (REPO_ROOT / "setup.py").read_text()
    match = re.search(r"install_requires=\[(.*?)\]", text, re.DOTALL)
    assert match, "setup.py must declare install_requires"
    assert re.search(r"[\'\"]openmm>=8\.2[\'\"]", match.group(1)), (
        "setup.py install_requires must include 'openmm>=8.2' so pip-built "
        "environments cannot resolve the legacy OpenMM 8.1.1"
    )


def test_installed_openmm_supports_pdbfixer_modeller():
    """Live runtime check of the attribute pdbfixer 1.12.0 calls.

    Skips (with a clear message) when running inside a legacy openmm < 8.2
    environment that has not been rebuilt yet; fails when an openmm >= 8.2
    is installed but lacks the attribute pdbfixer needs.
    """
    openmm = pytest.importorskip("openmm", reason="openmm is not installed")
    try:
        version = Version(openmm.__version__)
    except InvalidVersion:
        pytest.skip(f"unparseable openmm version: {openmm.__version__!r}")
    if version < Version("8.2"):
        pytest.skip(
            f"running inside the legacy openmm {openmm.__version__} "
            f"environment (pre-rebuild); rebuild the env from environment.yml "
            f"so the pip-pinned openmm==8.3.1 stays installed and "
            f"pdbfixer 1.12.0 works"
        )
    openmm_app = pytest.importorskip(
        "openmm.app", reason="openmm.app is not importable"
    )
    assert hasattr(openmm_app.Modeller, "_loadStandardHydrogenDefinitions"), (
        f"openmm {openmm.__version__} lacks "
        f"Modeller._loadStandardHydrogenDefinitions, which pdbfixer 1.12.0 "
        f"requires for Vina receptor preparation"
    )
