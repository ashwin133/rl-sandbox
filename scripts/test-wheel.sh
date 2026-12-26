#!/usr/bin/env bash
set -euo pipefail

workdir=$(mktemp -d)
trap 'rm -rf "$workdir"' EXIT

uv build --out-dir "$workdir/dist"
uv export --locked --no-emit-project --no-hashes > "$workdir/constraints.txt"
uv venv "$workdir/venv"
uv pip install --python "$workdir/venv/bin/python" -c "$workdir/constraints.txt" \
    "$workdir"/dist/*.whl pytest

# Preserve marker registration, but include packaging tests in this environment.
cp -R tests pyproject.toml "$workdir/"
cd "$workdir"
venv/bin/python -I -m pytest -o addopts= -v tests "$@"
