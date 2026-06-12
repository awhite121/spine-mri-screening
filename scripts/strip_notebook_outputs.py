#!/usr/bin/env python
from __future__ import annotations

import sys
from pathlib import Path

import nbformat


def strip_outputs(path: Path) -> None:
    nb = nbformat.read(path, as_version=4)
    for cell in nb.cells:
        if cell.cell_type == "code":
            cell["outputs"] = []
            cell["execution_count"] = None
    nbformat.write(nb, path)


if __name__ == "__main__":
    paths = [Path(p) for p in sys.argv[1:]] or list(Path("notebooks").rglob("*.ipynb"))
    for path in paths:
        strip_outputs(path)
        print(f"stripped {path}")
