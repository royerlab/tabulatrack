"""Write examples/notebooks/*.ipynb from examples/raw/*.py (run by pre-commit)."""

from pathlib import Path

import jupytext

HERE = Path(__file__).parent

for script in sorted((HERE / "raw").glob("*.py")):
    out = HERE / "notebooks" / f"{script.stem}.ipynb"
    nb = jupytext.read(script)
    nb.metadata = {"language_info": {"name": "python"}}
    for i, cell in enumerate(nb.cells):
        cell.id = f"cell-{i}"  # fixed ids: the same script gives the same file
    text = jupytext.writes(nb, fmt="ipynb").rstrip("\n") + "\n"
    if not out.exists() or out.read_text() != text:
        out.write_text(text)
        print(f"updated {out.relative_to(HERE.parent)}")
