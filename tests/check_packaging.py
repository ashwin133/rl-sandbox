"""Run explicitly with uv run pytest tests/check_packaging.py."""

import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_distributions(tmp_path: Path) -> None:
    subprocess.run(["uv", "build", "--out-dir", tmp_path], cwd=ROOT, check=True)
    (wheel,) = tmp_path.glob("*.whl")
    (sdist,) = tmp_path.glob("*.tar.gz")
    expected = {
        path.relative_to(ROOT).as_posix()
        for path in (ROOT / "rl_sandbox/models").rglob("*.py")
    }
    assert expected
    with zipfile.ZipFile(wheel) as whl, tarfile.open(sdist) as archive:
        contents = {
            wheel.name: set(whl.namelist()),
            sdist.name: {name.partition("/")[2] for name in archive.getnames()},
        }
    missing = {name: expected - files for name, files in contents.items()}
    assert not any(missing.values()), missing
    for files in contents.values():
        assert not any(path.startswith("models/") for path in files)

    env = tmp_path / "venv"
    subprocess.run(["uv", "venv", "--python", sys.executable, env], check=True)
    python = env / "bin/python"
    subprocess.run(["uv", "pip", "install", "--python", python, wheel], check=True)
    imports = """
from rl_sandbox.models.training import TrainingConfig
from rl_sandbox.envs.registry import EnvSpec
from rl_sandbox.training.reinforce import ReinforceTrainer
from rl_sandbox.policy.reinforce import ReinforcePolicy
"""
    subprocess.run([python, "-I", "-c", imports], cwd=tmp_path, check=True)
