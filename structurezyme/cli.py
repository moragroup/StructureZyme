# structurezyme/cli.py
import argparse
import getpass
import os
import sys
import tempfile
from importlib import resources
from pathlib import Path

from .config import RunConfig, PathsConfig, load_config
from .hosts import apply_host_defaults
from .manifest import Manifest
from .paths import RunLayout
from .runner import Runner


def _template() -> RunConfig:
    return RunConfig(paths=PathsConfig(output_root="", boltz_cache_dir=""))


def cmd_init(args) -> int:
    _template().write(args.output)
    print(f"Wrote template config to {args.output}")
    return 0


def cmd_run(args) -> int:
    cfg = load_config(args.config)
    cfg = apply_host_defaults(cfg, args.host)
    if args.force:
        cfg.runtime.force = args.force.split(",")
    Runner(cfg).run()
    return 0


def cmd_resume(args) -> int:
    layout = RunLayout(args.run_dir)
    cfg = load_config(layout.config_path)
    Runner(cfg).run()
    return 0


def cmd_step(args) -> int:
    layout = RunLayout(args.run_dir)
    cfg = load_config(layout.config_path)
    cfg.runtime.force = list(set(cfg.runtime.force) | {args.name})
    # Default: run ONLY the named module and stop (stop_after). With
    # --continue, run the module and let the rest of the pipeline follow,
    # recomputing any downstream step whose inputs changed.
    stop_after = None if args.cont else args.name
    Runner(cfg).run(stop_after=stop_after)
    return 0


def cmd_status(args) -> int:
    layout = RunLayout(args.run_dir)
    manifest_path = layout.manifest_path
    if not manifest_path.is_file():
        print(f"No manifest at {manifest_path}", file=sys.stderr)
        return 1
    m = Manifest.load(manifest_path)
    for name, rec in m.steps.items():
        wt = f"{rec.wall_time_s:.1f}s" if rec.wall_time_s else "-"
        print(f"{name:20s} {rec.status:20s} {wt}")
    return 0


DEFAULT_GPU_TYPE = "rtx6000"
DEFAULT_ENV_PATH = "/mnt/labs/data/mora/software/structurezyme-0.1.0/env"


def _default_env_path() -> str:
    return os.environ.get("STRUCTUREZYME_ENV", DEFAULT_ENV_PATH)


def _has_scratch() -> bool:
    return Path("/scratch").is_dir()


def _current_user() -> str:
    return os.environ.get("USER") or getpass.getuser()


def _scratch_tmp_dir() -> str:
    tmp = os.environ.get("TMPDIR")
    if tmp:
        return tmp
    if _has_scratch():
        return f"/scratch/{_current_user()}/tmp"
    return tempfile.gettempdir()


def render_sbatch(config_path, host, job_name, partition, gpus, time_limit,
                  gpu_type=DEFAULT_GPU_TYPE, env_path=None) -> str:
    """Render the Slurm submission script for a run.

    ``gpu_type`` non-empty renders ``--gres=gpu:<gpu_type>:<gpus>`` (AITHYRA's
    gpu/spot partitions reject a bare ``--gres=gpu:<N>``); an explicit empty
    string renders the bare form for external clusters that want it.
    """
    if gpu_type:
        gres_line = f"#SBATCH --gres=gpu:{gpu_type}:{gpus}"
    else:
        gres_line = f"#SBATCH --gres=gpu:{gpus}"
    tmpl = resources.files("structurezyme.templates").joinpath(
        "slurm.sbatch.j2").read_text()
    return tmpl.format(job_name=job_name, partition=partition,
                       gres_line=gres_line, gpus=gpus,
                       time_limit=time_limit, config_path=config_path, host=host,
                       env_path=env_path or _default_env_path())


def cmd_submit(args) -> int:
    script = render_sbatch(args.config, args.host or "default", args.job_name,
                           args.partition, args.gpus, args.time,
                           gpu_type=args.gpu_type, env_path=args.env_path)
    if args.dry_run:
        print(script)
        return 0
    import subprocess
    tmp_base = _scratch_tmp_dir()
    Path(tmp_base).mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", suffix=".sbatch", delete=False,
                                     dir=tmp_base) as fh:
        fh.write(script)
        path = fh.name
    try:
        subprocess.run(["sbatch", path], check=True)
    finally:
        os.unlink(path)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="structurezyme")
    sub = p.add_subparsers(dest="command", required=True)

    pi = sub.add_parser("init")
    pi.add_argument("--output", required=True)
    pi.set_defaults(func=cmd_init)

    pr = sub.add_parser("run")
    pr.add_argument("--config", required=True)
    pr.add_argument("--host", default=None)
    pr.add_argument("--force", default=None)
    pr.set_defaults(func=cmd_run)

    ps = sub.add_parser("resume")
    ps.add_argument("--run-dir", required=True)
    ps.set_defaults(func=cmd_resume)

    pst = sub.add_parser("step")
    pst.add_argument("name")
    pst.add_argument("--run-dir", required=True)
    pst.add_argument("--continue", dest="cont", action="store_true",
                     help="Also run downstream steps after NAME (recomputing "
                          "any whose inputs changed). Default runs only NAME.")
    pst.set_defaults(func=cmd_step)

    pstat = sub.add_parser("status")
    pstat.add_argument("--run-dir", required=True)
    pstat.set_defaults(func=cmd_status)

    psub = sub.add_parser("submit")
    psub.add_argument("--config", required=True)
    psub.add_argument("--host", default=None)
    psub.add_argument("--job-name", default="structurezyme")
    psub.add_argument("--partition", default="gpu")
    psub.add_argument("--gpus", type=int, default=1)
    psub.add_argument("--gpu-type", default=DEFAULT_GPU_TYPE,
                      help="GPU model for --gres (AITHYRA gpu/spot partitions "
                           "require an explicit type, e.g. rtx6000). Pass an "
                           "empty string for a bare --gres=gpu:N on external "
                           "clusters.")
    psub.add_argument("--env-path", default=_default_env_path(),
                      help="Python env baked into the rendered script as the "
                           "STRUCTUREZYME_ENV default (falls back to the "
                           "$STRUCTUREZYME_ENV variable).")
    psub.add_argument("--time", default="24:00:00")
    psub.add_argument("--dry-run", action="store_true")
    psub.set_defaults(func=cmd_submit)

    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
