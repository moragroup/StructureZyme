# tests/test_hosts.py
import getpass
import os

import pytest
from structurezyme.config import RunConfig, PathsConfig
from structurezyme.hosts import load_host_profile, apply_host_defaults


def _user():
    return os.environ.get("USER") or getpass.getuser()


def test_default_profile_has_keys():
    prof = load_host_profile("default")
    assert "boltz_cache_dir" in prof
    assert "chai_downloads_dir" in prof
    assert "squidly_weights_dir" in prof
    assert "placer_env_path" in prof


def test_default_profile_points_at_shared_mora_paths():
    prof = load_host_profile("default")
    # output_root must be shared NFS scratch (/netscratch), visible from
    # login01 and all GPU nodes; node-local /scratch is only for TMPDIR.
    assert prof["output_root"] == "/netscratch/${USER}/structurezyme_runs"
    assert prof["boltz_cache_dir"] == "/mnt/labs/data/mora/models/boltz/2.2.1"
    assert prof["squidly_weights_dir"] == (
        "/mnt/labs/data/mora/models/squidly/0.1.0/models")
    assert prof["chai_downloads_dir"] == "/mnt/labs/data/mora/models/chai/0.6.1"
    assert prof["placer_env_path"] == "/mnt/labs/data/mora/software/PLACER/env"


def test_apply_does_not_override_explicit(tmp_path):
    cfg = RunConfig(paths={"output_root": "/explicit", "boltz_cache_dir": "/explicit/cache"})
    out = apply_host_defaults(cfg, "default")
    assert out.paths.output_root == "/explicit"
    assert out.paths.boltz_cache_dir == "/explicit/cache"


def test_empty_construct_then_host_apply_fills_paths():
    # Multi-user flow: construct with no core paths, let the host profile fill.
    cfg = RunConfig(paths={})
    assert cfg.paths.output_root == ""
    assert cfg.paths.boltz_cache_dir == ""
    out = apply_host_defaults(cfg, "default")
    prof = load_host_profile("default")
    assert out.paths.output_root == f"/netscratch/{_user()}/structurezyme_runs"
    assert out.paths.boltz_cache_dir == prof["boltz_cache_dir"]
    assert out.paths.squidly_weights_dir == prof["squidly_weights_dir"]
    assert out.paths.chai_downloads_dir == prof["chai_downloads_dir"]
    assert out.paths.placer_env_path == prof["placer_env_path"]
    # validate_paths passes once defaults are applied
    out.paths.input_csv = "/some/in.csv"
    out.validate_paths()


def test_host_apply_expands_user_var_even_when_user_env_unset(monkeypatch):
    monkeypatch.delenv("USER", raising=False)
    cfg = RunConfig(paths={})
    out = apply_host_defaults(cfg, "default")
    assert "${USER}" not in out.paths.output_root
    assert out.paths.output_root == f"/netscratch/{getpass.getuser()}/structurezyme_runs"


def test_host_apply_expands_user_var_from_env(monkeypatch):
    monkeypatch.setenv("USER", "alice")
    cfg = RunConfig(paths={})
    out = apply_host_defaults(cfg, "default")
    assert out.paths.output_root == "/netscratch/alice/structurezyme_runs"


def test_host_apply_keeps_explicit_paths_verbatim():
    cfg = RunConfig(paths={"output_root": "/explicit/${USER}/runs",
                           "boltz_cache_dir": "/explicit/cache"})
    out = apply_host_defaults(cfg, "default")
    assert out.paths.output_root == f"/explicit/{_user()}/runs"
    assert out.paths.boltz_cache_dir == "/explicit/cache"


def test_paths_config_expands_tilde():
    p = PathsConfig(output_root="~/structurezyme_runs", boltz_cache_dir="/c")
    p.expand_path_vars()
    assert p.output_root == os.path.expanduser("~/structurezyme_runs")
    assert p.boltz_cache_dir == "/c"


def test_paths_config_expansion_leaves_plain_paths_alone():
    p = PathsConfig(output_root="/o", boltz_cache_dir="/c", input_csv="/in.csv",
                    squidly_weights_dir="/w", placer_env_path="/p",
                    chai_downloads_dir="/ch")
    p.expand_path_vars()
    assert (p.output_root, p.boltz_cache_dir, p.input_csv) == ("/o", "/c", "/in.csv")
    assert (p.squidly_weights_dir, p.placer_env_path, p.chai_downloads_dir) == ("/w", "/p", "/ch")


def test_host_apply_does_not_override_explicit_chai_dir(tmp_path):
    cfg = RunConfig(paths={})
    out = apply_host_defaults(cfg, "default")
    assert out.paths.chai_downloads_dir == "/mnt/labs/data/mora/models/chai/0.6.1"
    explicit = RunConfig(paths={"chai_downloads_dir": "/my/chai"})
    out2 = apply_host_defaults(explicit, "default")
    assert out2.paths.chai_downloads_dir == "/my/chai"


def test_validate_paths_raises_when_core_paths_missing():
    cfg = RunConfig(paths={})
    with pytest.raises(ValueError, match="missing required path"):
        cfg.validate_paths()


def test_validate_paths_returns_self_when_ok():
    cfg = RunConfig(paths={"output_root": "/o", "boltz_cache_dir": "/c", "input_csv": "/in.csv"})
    assert cfg.validate_paths() is cfg
