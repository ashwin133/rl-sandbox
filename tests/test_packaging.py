"""Checks for the installed wheel and its distribution archives."""

import sys
import tarfile
import zipfile
from pathlib import Path

import pytest


@pytest.mark.packaging
def test_package_imported_from_virtualenv() -> None:
    import rl_sandbox

    assert Path(rl_sandbox.__file__).resolve().is_relative_to(sys.prefix)


@pytest.mark.packaging
def test_wheel_excludes_checkpoints() -> None:
    (wheel,) = Path("dist").glob("*.whl")
    with zipfile.ZipFile(wheel) as archive:
        assert not any(name.startswith("models/") for name in archive.namelist())


@pytest.mark.packaging
def test_sdist_excludes_checkpoints() -> None:
    (sdist,) = Path("dist").glob("*.tar.gz")
    with tarfile.open(sdist) as archive:
        assert not any(
            name.partition("/")[2].startswith("models/") for name in archive.getnames()
        )
