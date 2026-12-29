"""Execute one or all comparison notebooks in-place with nbclient."""

from __future__ import annotations

from pathlib import Path
import sys
import time

import nbformat
from nbclient import NotebookClient

HERE = Path(__file__).resolve().parent


def execute_notebook(path: Path, timeout: int = 300) -> float:
    """Execute a Jupyter notebook in-place and persist all cell outputs."""
    t0 = time.perf_counter()
    nb = nbformat.read(path, as_version=4)
    client = NotebookClient(
        nb,
        timeout=timeout,
        kernel_name="python3",
        resources={"metadata": {"path": str(path.parent)}},
    )
    client.execute()
    nbformat.write(nb, path)
    return time.perf_counter() - t0


def main(args: list[str]) -> int:
    if args:
        targets = [Path(a) if Path(a).is_absolute() else HERE / a for a in args]
    else:
        targets = sorted(HERE.glob("[0-9][0-9]_*.ipynb"))
    if not targets:
        print("No notebooks found.")
        return 1
    for nb_path in targets:
        print(f"Executing {nb_path.name} ...", flush=True)
        elapsed = execute_notebook(nb_path)
        print(f"  OK ({elapsed:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
