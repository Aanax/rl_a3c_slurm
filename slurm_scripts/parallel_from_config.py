#!/usr/bin/env python3
"""Generate a Slurm script and optionally submit isolated repeat jobs.

Only the Slurm script is a generated launch input. Receipts, workdirs and
canonical log links are created exclusively by --submit. Existing historical
launchers and snapshots are not modified.
"""
import argparse
import configparser
import hashlib
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys


def file_hash(path):
    """Fingerprint an existing input without writing a manifest file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_hash(root):
    """Hash relative Python paths and bytes in deterministic source order."""
    digest = hashlib.sha256()
    for path in sorted((root / "src").rglob("*.py")):
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def present(path):
    """Treat dangling symlinks as occupied paths too."""
    return path.exists() or path.is_symlink()


def load_inputs(config_path):
    """Read explicit resources and validate paths used by the job template.

    This validates the launcher interface, not the complete training schema.
    Training still parses DEFAULT through src/main.py. No torch import or
    training code is executed during preparation.
    """
    if not config_path.is_file() or config_path.parent.name != "configs":
        raise ValueError("CONFIG must be an existing snapshot configs/*.ini file")
    root = config_path.parent.parent
    if not (root / "src/main.py").is_file():
        raise ValueError("snapshot is missing src/main.py")
    config = configparser.ConfigParser()
    with config_path.open(encoding="utf-8") as stream:
        config.read_file(stream)
    required = {"partition", "time", "cpus_per_task"}
    if not config.has_section("slurm"):
        raise ValueError("CONFIG requires [slurm]: partition, time, cpus_per_task")
    optional = {"gres", "mem"}
    unknown = set(config["slurm"]) - set(config.defaults()) - required - optional
    if unknown:
        raise ValueError("unsupported [slurm] fields: " + ", ".join(sorted(unknown)))
    resources = {key: config.get("slurm", key) for key in required}
    if not re.fullmatch(r"[A-Za-z0-9_.-]+(?:,[A-Za-z0-9_.-]+)*", resources["partition"]):
        raise ValueError("invalid Slurm partition")
    duration = re.fullmatch(r"(?:(\d+)-)?(\d+):([0-5]\d):([0-5]\d)", resources["time"])
    if not duration or not any(int(value or 0) for value in duration.groups()):
        raise ValueError("Slurm time must be positive HH:MM:SS or D-HH:MM:SS")
    cpus = int(resources["cpus_per_task"])
    if cpus < 1:
        raise ValueError("cpus_per_task must be a positive integer")
    resources["cpus_per_task"] = str(cpus)
    gpu_text = config.get("DEFAULT", "gpu_ids", fallback="-1")
    gpu_ids = [int(value.strip()) for value in gpu_text.split(",")] if gpu_text else [-1]
    if any(value < -1 for value in gpu_ids):
        raise ValueError("gpu_ids entries must be -1 or nonnegative")
    requested_gpus = max(gpu_ids) + 1
    gres = config.get("slurm", "gres", fallback="").strip()
    if gres:
        allocation = re.fullmatch(r"gpu:(?:[A-Za-z0-9_.-]+:)?([1-9]\d*)", gres)
        if not allocation:
            raise ValueError("gres must be gpu:COUNT or gpu:TYPE:COUNT")
        if not requested_gpus or int(allocation.group(1)) < requested_gpus:
            raise ValueError("gres allocation does not match gpu_ids")
        resources["gres"] = gres
    elif requested_gpus:
        raise ValueError("GPU gpu_ids require explicit sufficient [slurm] gres")
    memory = config.get("slurm", "mem", fallback="").strip()
    if memory:
        if not re.fullmatch(r"[1-9]\d*[KMGTP]?", memory, flags=re.IGNORECASE):
            raise ValueError("mem must be a positive integer with optional K/M/G/T/P unit")
        resources["mem"] = memory
    experiment = config.get("DEFAULT", "experiment_name")
    environment = config.get("DEFAULT", "env")
    for label, value in (("experiment_name", experiment), ("env", environment)):
        if value in (".", "..") or not re.fullmatch(r"[A-Za-z0-9_.-]+", value):
            raise ValueError(label + " must be a safe filename component")
    env_name = config.get("DEFAULT", "env_config", fallback="configs/envs_config.json")
    env_relative = Path(env_name)
    if env_relative.is_absolute() or env_relative.parts[:1] != ("configs",):
        raise ValueError("env_config must be relative to snapshot configs/")
    env_path = (root / env_relative).resolve()
    configs_root = (root / "configs").resolve()
    if (os.path.commonpath([str(configs_root), str(env_path)]) != str(configs_root)
            or not env_path.is_file()):
        raise ValueError("env_config must resolve to an existing snapshot configs/ file")
    return root, resources, experiment, environment, env_path


def render(root, config_path, resources, experiment, env_path):
    """Render a pure job script with pinned inputs and quoted absolute paths.

    ENV, RUN_ID and CONDA_ROOT are runtime arguments, so selecting another
    Conda installation or environment does not rewrite the experiment script.
    """
    quote = shlex.quote
    extra_resources = "".join(
        "#SBATCH --%s=%s\n" % (key, resources[key])
        for key in ("gres", "mem") if key in resources
    )
    return f'''#!/usr/bin/env bash
#SBATCH --job-name={experiment}
#SBATCH --partition={resources["partition"]}
#SBATCH --time={resources["time"]}
#SBATCH --cpus-per-task={resources["cpus_per_task"]}
{extra_resources}
set -euo pipefail
if [[ -z ${{SLURM_JOB_ID:-}} ]]; then
    echo "This script requires an allocated Slurm job" >&2
    exit 1
fi
if [[ $# -ne 3 || -z $1 || ! $2 =~ ^([1-9]|10)$ || $3 != /* ]]; then
    echo "Usage: $0 ENV RUN_ID CONDA_ROOT" >&2
    exit 1
fi
snapshot_root={quote(str(root))}
config_path={quote(str(config_path))}
conda_env=$1
run_id=$2
conda_root=$3
if [[ ! -f "$conda_root/bin/activate" || ! -r "$conda_root/bin/activate" ]]; then
    echo "Conda installation must contain readable bin/activate: $conda_root" >&2
    exit 1
fi
cd -- "$snapshot_root/run_workdirs/$run_id"
# Existing activation scripts reference unset variables; keep strict mode afterward.
set +u
source "$conda_root/bin/activate" "$conda_env"
set -u
# Verify the reviewed inputs in memory, without creating a checksum file.
python - "$snapshot_root" "$config_path" {quote(file_hash(config_path))} \\
    {quote(source_hash(root))} {quote(str(env_path))} {quote(file_hash(env_path))} <<'CHECK'
import hashlib
from pathlib import Path
import sys

root, config, config_digest, source_digest, env_config, env_digest = sys.argv[1:]
root = Path(root)
digest = hashlib.sha256()
for path in sorted((root / "src").rglob("*.py")):
    digest.update(path.relative_to(root).as_posix().encode("utf-8"))
    digest.update(b"\\0")
    digest.update(path.read_bytes())
    digest.update(b"\\0")
if (hashlib.sha256(Path(config).read_bytes()).hexdigest() != config_digest
        or digest.hexdigest() != source_digest
        or hashlib.sha256(Path(env_config).read_bytes()).hexdigest() != env_digest):
    raise SystemExit("Snapshot source/config changed after Slurm generation")
CHECK
python "$snapshot_root/src/main.py" "$config_path" "$run_id" \\
    | tee "mytask_logs/mytask.log.${{SLURM_JOB_ID}}"
'''


def write_script(path, content, root):
    """Syntax-check in memory, then create exclusively or reuse identical bytes."""
    if os.path.commonpath([str(root), str(path.parent.resolve())]) != str(root):
        raise ValueError("Slurm script directory must stay inside the snapshot")
    subprocess.run(["bash", "-n"], input=content, universal_newlines=True, check=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    if present(path):
        if path.is_symlink() or path.read_bytes() != content.encode("utf-8"):
            raise ValueError("refusing to overwrite changed Slurm script: " + str(path))
        return
    with path.open("x", encoding="utf-8") as stream:
        stream.write(content)


def submission_paths(root, experiment, runs_root, logs_root):
    """Check snapshot/output guards without creating or changing any file."""
    if root.parent != runs_root.resolve() or root.name != experiment:
        raise ValueError("--submit requires an immutable "
                         "<runs-root>/<experiment_name> snapshot")
    workdirs = root / "run_workdirs"
    receipt = root / ("run_ids_" + experiment + ".txt")
    canonical = logs_root.resolve() / experiment
    # Canonical links must not occupy the receipt or a run's own log tree.
    # Otherwise preparation could collide with outputs it is about to create.
    for path in (receipt, workdirs):
        common = os.path.commonpath([str(path), str(canonical)])
        if common in (str(path), str(canonical)):
            raise ValueError("--logs-root must keep canonical logs "
                             "separate from runtime paths")
    for path in (receipt, workdirs, canonical):
        if present(path):
            raise ValueError("refusing to reuse runtime path: " + str(path))
    return workdirs, receipt, canonical


def submit(root, script, experiment, environment, conda_env, conda_root,
           runs_root, logs_root, count):
    """Submit independent jobs, preserving every successful raw receipt.

    Recheck guards after generation and reserve the receipt exclusively.
    Partial failures never trigger automatic retries or cancellation.
    """
    workdirs, receipt, canonical = submission_paths(root, experiment, runs_root, logs_root)
    # Reserve the receipt before preparing outputs; a failed preparation must
    # also require inspection rather than a blind repeat of the launch.
    with receipt.open("x", encoding="utf-8") as stream:
        canonical.parent.mkdir(parents=True, exist_ok=True)
        canonical.mkdir()
        workdirs.mkdir()
        for run_id in range(1, count + 1):
            workdir = workdirs / str(run_id)
            (workdir / "logs" / experiment).mkdir(parents=True)
            (workdir / "trained_models").mkdir()
            (workdir / "mytask_logs").mkdir()
            (workdir / "configs").symlink_to(root / "configs", target_is_directory=True)
            log_name = environment + "_log_" + str(run_id)
            (canonical / log_name).symlink_to(workdir / "logs" / experiment / log_name)
        for run_id in range(1, count + 1):
            logs = workdirs / str(run_id) / "mytask_logs"
            command = [
                "sbatch", "--parsable", "--output=" + str(logs / "slurm-%j.out"),
                "--error=" + str(logs / "slurm-%j.err"), str(script),
                conda_env, str(run_id), str(conda_root),
            ]
            result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                    universal_newlines=True)
            if result.stderr:
                sys.stderr.write(result.stderr)
            # Save the raw response before interpreting success. Even malformed
            # output may describe a scheduler action that must not be repeated.
            if result.stdout:
                stream.write(result.stdout)
                if not result.stdout.endswith("\n"):
                    stream.write("\n")
                stream.flush()
            if result.returncode:
                print("Submission failed at run %d; inspect retained receipt: %s" %
                      (run_id, receipt), file=sys.stderr)
                return result.returncode
            job_id = result.stdout.rstrip("\n")
            if not re.fullmatch(r"[0-9]+(?:;[A-Za-z0-9_.-]+)?", job_id):
                raise ValueError(
                    "sbatch returned an invalid/empty parsable ID; "
                    "inspect scheduler and retained receipt before retrying"
                )
            print("Run %d: %s" % (run_id, job_id))
    return 0


def main():
    """Parse the shared CLI; generation never implies permission to submit."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--env", required=True, help="Conda environment name or path")
    parser.add_argument("--conda-root", required=True, type=Path,
                        help="Absolute Conda installation prefix containing bin/activate")
    parser.add_argument("--runs-root", required=True, type=Path,
                        help="Absolute parent directory of immutable experiment snapshots")
    parser.add_argument("--logs-root", required=True, type=Path,
                        help="Absolute directory for canonical experiment log links")
    parser.add_argument("--runs", required=True, type=int, choices=range(1, 11))
    parser.add_argument("--submit", action="store_true")
    args = parser.parse_args()
    if (not args.env or not args.env.isprintable()
            or (not Path(args.env).is_absolute()
                and (args.env in (".", "..") or args.env.startswith("-")
                     or not re.fullmatch(r"[A-Za-z0-9_.-]+", args.env)))):
        parser.error("--env must be a Conda name or absolute prefix without control characters")
    for name in ("conda_root", "runs_root", "logs_root"):
        path = getattr(args, name)
        if not path.is_absolute() or not str(path).isprintable():
            parser.error("--%s must be an absolute path without control characters" %
                         name.replace("_", "-"))
    config_path = args.config.resolve()
    root, resources, experiment, environment, env_path = load_inputs(config_path)
    script = root / "slurm_scripts/our" / ("run_from_config_" + experiment + ".sh")
    if args.submit:
        # Preparation may run without Conda installed; submission must fail
        # before creating runtime outputs when this installation is unusable.
        activation = args.conda_root / "bin/activate"
        if not activation.is_file() or not os.access(activation, os.R_OK):
            raise ValueError("--conda-root must contain readable bin/activate")
        submission_paths(root, experiment, args.runs_root, args.logs_root)
    write_script(script, render(root, config_path, resources, experiment, env_path), root)
    print("Slurm script: " + str(script))
    if args.submit:
        return submit(root, script, experiment, environment,
                      args.env, args.conda_root, args.runs_root, args.logs_root, args.runs)
    return 0


try:
    sys.exit(main())
except (OSError, ValueError, configparser.Error, subprocess.CalledProcessError) as error:
    print("Launch preparation failed: " + str(error), file=sys.stderr)
    sys.exit(1)
