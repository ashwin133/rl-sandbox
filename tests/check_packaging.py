"""Run the existing test suite against a clean wheel installation."""

import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]


def check_packaging(tmp: Path) -> None:
    subprocess.run(["uv", "build", "--out-dir", tmp], cwd=ROOT, check=True)
    (wheel,) = tmp.glob("*.whl")
    (sdist,) = tmp.glob("*.tar.gz")
    with zipfile.ZipFile(wheel) as whl, tarfile.open(sdist) as archive:
        assert not any(name.startswith("models/") for name in whl.namelist())
        assert not any(
            name.partition("/")[2].startswith("models/") for name in archive.getnames()
        )

    # Constrain versions without installing the checkout or undeclared dependencies.
    constraints = tmp / "constraints.txt"
    with constraints.open("w") as output:
        subprocess.run(
            ["uv", "export", "--locked", "--no-emit-project", "--no-hashes"],
            cwd=ROOT,
            stdout=output,
            check=True,
        )
    env = tmp / "venv"
    subprocess.run(["uv", "venv", "--python", sys.executable, env], check=True)
    python = env / "bin/python"
    subprocess.run(
        [
            "uv",
            "pip",
            "install",
            "--python",
            python,
            "-c",
            constraints,
            wheel,
            "pytest",
        ],
        check=True,
    )
    shutil.copytree(
        ROOT / "tests", tmp / "tests", ignore=shutil.ignore_patterns("__pycache__")
    )
    subprocess.run([python, "-I", "-m", "pytest", "-v", "tests"], cwd=tmp, check=True)


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        check_packaging(Path(directory))
