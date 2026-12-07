"""No internal paths, names or hidden-split ids in the files of the repo."""

import base64
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

# base64, so that this file does not match itself
_ENCODED = [
    "L2hwYy8=",
    "L2hvbWUv",
    "dGV1bi5odWlqYmVu",
    "YnJ1bm8=",
    "YXV0b3Jlc2VhcmNo",
    "VEFCVUxBVFJBQ0tfRklOQUw=",
    "Y3piaW9odWI=",
    "MTUxMDI5X0UxLTE=",
    "MTUxMDI5X0UxLTU=",
    "MTUxMTAxX0UzLTEy",
    "MTUwMzA5LTA0",
    "MTUwMzEwLTEx",
    "MTYwMTEyLTA2",
]
FORBIDDEN = [base64.b64decode(s).decode() for s in _ENCODED]
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]*[a-zA-Z]")

# (file, text) pairs that are legitimate
ALLOWED: set[tuple[str, str]] = set()


def _repo_files() -> list[Path]:
    if shutil.which("git") is None or not (ROOT / ".git").exists():
        pytest.skip("not a git checkout")
    out = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return [ROOT / f for f in out.splitlines() if (ROOT / f).is_file()]


def test_no_leaks() -> None:
    hits = []
    for path in _repo_files():
        raw = path.read_bytes()
        if b"\0" in raw:
            continue  # binary
        text = raw.decode("utf-8", errors="ignore")
        rel = str(path.relative_to(ROOT))
        found = [s for s in FORBIDDEN if s in text] + EMAIL.findall(text)
        hits += [f"{rel}: {s}" for s in found if (rel, s) not in ALLOWED]
    assert not hits, "\n".join(hits)
