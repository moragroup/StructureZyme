# tests/test_submit.py
import subprocess
from pathlib import Path

import pytest

from structurezyme.cli import (
    DEFAULT_GPU_TYPE,
    render_sbatch,
    main,
    _scratch_tmp_dir,
)


def _cfg(tmp_path):
    cfg = tmp_path / "run.yml"
    cfg.write_text("paths:\n  output_root: /o\n  boltz_cache_dir: /c\n")
    return cfg


def test_render_sbatch_contains_run_command(tmp_path):
    cfg = _cfg(tmp_path)
    script = render_sbatch(str(cfg), host="default", job_name="sz",
                           partition="gpu", gpus=1, time_limit="24:00:00")
    assert "structurezyme run --config" in script
    assert "--partition=gpu" in script
    assert "--gres=gpu:rtx6000:1" in script


def test_render_sbatch_includes_config_host_jobname_time(tmp_path):
    cfg = _cfg(tmp_path)
    script = render_sbatch(str(cfg), host="myhost", job_name="myjob",
                           partition="short", gpus=2, time_limit="01:00:00")
    assert str(cfg) in script
    assert "--host myhost" in script
    assert "--job-name=myjob" in script
    assert "--time=01:00:00" in script
    assert "--gres=gpu:rtx6000:2" in script


def test_render_sbatch_default_gpu_type_is_rtx6000():
    assert DEFAULT_GPU_TYPE == "rtx6000"


def test_render_sbatch_custom_gpu_type(tmp_path):
    cfg = _cfg(tmp_path)
    script = render_sbatch(str(cfg), host="default", job_name="sz",
                           partition="gpu", gpus=1, time_limit="24:00:00",
                           gpu_type="h100")
    assert "--gres=gpu:h100:1" in script
    assert "rtx6000" not in script


def test_render_sbatch_empty_gpu_type_bares_gres(tmp_path):
    cfg = _cfg(tmp_path)
    script = render_sbatch(str(cfg), host="default", job_name="sz",
                           partition="gpu", gpus=1, time_limit="24:00:00",
                           gpu_type="")
    assert "--gres=gpu:1" in script
    assert "rtx6000" not in script


def test_render_sbatch_uses_scratch_tmpdir_and_trap(tmp_path):
    cfg = _cfg(tmp_path)
    script = render_sbatch(str(cfg), host="default", job_name="sz",
                           partition="gpu", gpus=1, time_limit="24:00:00")
    assert 'export TMPDIR="/scratch/${USER}/tmp/${SLURM_JOB_ID}"' in script
    assert 'export TEMP="${TMPDIR}"' in script
    assert 'export TMP="${TMPDIR}"' in script
    assert 'export APPTAINER_TMPDIR="${TMPDIR}"' in script
    assert 'export SINGULARITY_TMPDIR="${TMPDIR}"' in script
    assert 'mkdir -p "${TMPDIR}"' in script
    assert "trap 'rm -rf \"${TMPDIR}\"' EXIT" in script
    assert 'export HF_HOME="${HF_HOME:-/scratch/${USER}/.cache/huggingface}"' in script
    assert 'export TORCH_HOME="${TORCH_HOME:-/scratch/${USER}/.cache/torch}"' in script


def test_render_sbatch_exports_structurezyme_env(tmp_path):
    cfg = _cfg(tmp_path)
    script = render_sbatch(str(cfg), host="default", job_name="sz",
                           partition="gpu", gpus=1, time_limit="24:00:00",
                           env_path="/custom/env")
    assert 'export STRUCTUREZYME_ENV="${STRUCTUREZYME_ENV:-/custom/env}"' in script
    assert "unset VIRTUAL_ENV PYTHONHOME PYTHONPATH" in script
    assert 'conda activate "$STRUCTUREZYME_ENV"' in script
    assert "/mnt/nfs/vol8t/software/software/miniforge/25.9.1/etc/profile.d/conda.sh" in script
    assert 'export PATH="${STRUCTUREZYME_ENV}/bin:${PATH}"' in script
    assert 'export FASTRELAX_ENV="${FASTRELAX_ENV:-/mnt/labs/data/mora/software/RosettaFastRelax/env}"' in script
    assert "/mnt/labs/data/mora/models/chai/0.6.1" in script


def test_submit_dry_run_prints_script(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("STRUCTUREZYME_ENV", raising=False)
    cfg = _cfg(tmp_path)
    rc = main(["submit", "--config", str(cfg), "--dry-run"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "structurezyme run --config" in out
    assert "#SBATCH" in out
    assert "--gres=gpu:rtx6000:1" in out
    assert ("STRUCTUREZYME_ENV:-/mnt/labs/data/mora/software/"
            "structurezyme-0.1.0/env") in out


def test_submit_dry_run_honors_env_path_flag(tmp_path, capsys):
    cfg = _cfg(tmp_path)
    rc = main(["submit", "--config", str(cfg), "--dry-run",
               "--env-path", "/other/env"])
    assert rc == 0
    out = capsys.readouterr().out
    assert 'STRUCTUREZYME_ENV:-/other/env' in out


def _capture_sbatch_call(monkeypatch, captured):
    def fake_run(cmd, check=None):
        captured["cmd"] = list(cmd)
        captured["content"] = Path(cmd[1]).read_text()
        captured["under_dir"] = cmd[1]

    monkeypatch.setattr(subprocess, "run", fake_run)


def test_submit_writes_sbatch_outside_tmp(tmp_path, monkeypatch):
    monkeypatch.setenv("TMPDIR", str(tmp_path / "submit_tmp"))
    cfg = _cfg(tmp_path)
    captured = {}
    _capture_sbatch_call(monkeypatch, captured)
    rc = main(["submit", "--config", str(cfg)])
    assert rc == 0
    script_path = captured["under_dir"]
    assert str(script_path).startswith(str(tmp_path / "submit_tmp"))
    assert not str(script_path).startswith("/tmp/")
    assert captured["cmd"][0] == "sbatch"
    assert "structurezyme run --config" in captured["content"]
    assert not Path(script_path).exists()


def test_scratch_tmp_dir_prefers_tmpdir_env(monkeypatch, tmp_path):
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    assert _scratch_tmp_dir() == str(tmp_path)


def test_scratch_tmp_dir_uses_scratch_when_tmpdir_unset(monkeypatch):
    monkeypatch.delenv("TMPDIR", raising=False)
    monkeypatch.setattr("structurezyme.cli._has_scratch", lambda: True)
    monkeypatch.setattr("structurezyme.cli._current_user", lambda: "tester")
    assert _scratch_tmp_dir() == "/scratch/tester/tmp"


def test_scratch_tmp_dir_falls_back_to_gettempdir(monkeypatch):
    import tempfile as tempfile_mod
    monkeypatch.delenv("TMPDIR", raising=False)
    monkeypatch.setattr("structurezyme.cli._has_scratch", lambda: False)
    assert _scratch_tmp_dir() == tempfile_mod.gettempdir()
