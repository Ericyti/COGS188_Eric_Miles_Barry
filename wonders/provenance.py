"""What produced a result: source revision and hashes, weights hashes, interpreter and package versions."""
import hashlib
import json
import platform
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Everything that can change a game or an agent's choice (tests and docs are excluded).
SOURCE_GLOBS = ("SevenWondersEnv/SevenWonEnv/**/*.py", "SevenWondersEnv/SevenWonEnv/**/*.json", "wonders/**/*.py",
                "scripts/*.py")
PACKAGES = ("numpy", "pandas", "gymnasium", "pytest")


def sha256_file(path):
    """SHA-256 of a file's contents with line endings normalised to LF, so a checkout's line-ending setting
    (the same normalisation ``source_hash`` applies) does not change the hash."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def source_files():
    files = set()
    for pattern in SOURCE_GLOBS:
        files.update(p for p in ROOT.glob(pattern) if p.is_file() and "__pycache__" not in p.parts)
    return sorted(files)


def source_hash():
    """SHA-256 over the code and card data (paths and contents, line endings normalised to LF)."""
    h = hashlib.sha256()
    for path in source_files():
        h.update(path.relative_to(ROOT).as_posix().encode())
        h.update(b"\0")
        h.update(path.read_bytes().replace(b"\r\n", b"\n"))
        h.update(b"\0")
    return h.hexdigest()


def _git(*args):
    try:
        out = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=20)
        return out.stdout.strip() if out.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def weights_files(agent_specs):
    """{spec: (path, sha256)} for agents that load weights (the tuned agent's default file included)."""
    from wonders.agents import DEFAULT_TUNED_WEIGHTS, parse_spec

    out = {}
    for spec in agent_specs:
        name, kwargs = parse_spec(spec)
        path = kwargs.get("weights", DEFAULT_TUNED_WEIGHTS if name == "tuned" else None)
        if path:
            full = Path(path) if Path(path).is_absolute() else ROOT / path
            out[spec] = {"path": str(path), "sha256": sha256_file(full) if full.exists() else None}
    return out


def provenance(agent_specs=()):
    status = _git("status", "--porcelain", "--untracked-files=no", "--", "SevenWondersEnv", "wonders", "scripts")
    versions = {}
    for name in PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return {
        "created": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "git_commit": _git("rev-parse", "HEAD"),
        "git_source_dirty": bool(status) if status is not None else None,
        "source_sha256": source_hash(),
        "weights": weights_files(agent_specs),
        "python": sys.version.split()[0],
        "packages": versions,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
    }


def check_frozen(frozen_path, agent_specs, allow_other_mc=False):
    """Raise unless the code and every weights file match the frozen settings and (unless `allow_other_mc`, for
    descriptive budget curves) every Monte Carlo spec is the frozen one. Returns the frozen record."""
    from wonders.agents import parse_spec

    with open(frozen_path, "rt", encoding="utf-8") as f:
        frozen = json.load(f)
    problems = []
    if frozen["source_sha256"] != source_hash():
        problems.append("source code changed since freezing (source_sha256 differs)")
    for spec, info in weights_files(agent_specs).items():
        if info["sha256"] != frozen["tuned_weights_sha256"]:
            problems.append("{} weights {} differ from the frozen weights".format(spec, info["path"]))
    for spec in agent_specs:
        if parse_spec(spec)[0] == "mc" and spec != frozen["mc_spec"] and not allow_other_mc:
            problems.append("{} is not the frozen Monte Carlo setting {}".format(spec, frozen["mc_spec"]))
    if problems:
        raise SystemExit("refusing to run a final evaluation: " + "; ".join(problems))
    return frozen
