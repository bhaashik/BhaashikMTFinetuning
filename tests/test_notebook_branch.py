"""Check notebook setup without downloading a model or changing a checkout."""

import ast
import json
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BRANCH = "refactor/parallel-data"


@pytest.mark.parametrize("path", sorted((ROOT / "notebooks").glob("0[1-4]*.ipynb")))
def test_checkout_before_install(path, tmp_path):
    cells = json.loads(path.read_text(encoding="utf8"))["cells"]
    source = next(
        "".join(cell["source"])
        for cell in cells
        if "BhaashikMTFinetuning.git" in "".join(cell["source"])
    )
    tree = ast.parse(source)
    clone = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.List)
        and any(getattr(item, "value", None) == "clone" for item in node.elts)
    )
    assert [item.value for item in clone.elts[:4]] == [
        "git",
        "clone",
        "--branch",
        BRANCH,
    ]
    guard = next(
        node
        for node in tree.body
        if isinstance(node, ast.If) and ".git" in ast.unparse(node.test)
    )
    assert guard.lineno < clone.lineno
    code = compile(ast.Module(body=[guard], type_ignores=[]), str(path), "exec")
    context = {"ROOT": tmp_path, "subprocess": subprocess}
    subprocess.run(["git", "init", "-q", "-b", "unrelated", str(tmp_path)], check=True)
    with pytest.raises(RuntimeError, match=BRANCH):
        exec(code, context)  # noqa: S102 - run only the tracked setup guard in a temporary Git repository.
    subprocess.run(
        ["git", "-C", str(tmp_path), "symbolic-ref", "HEAD", "refs/heads/" + BRANCH],
        check=True,
    )
    exec(code, context)  # noqa: S102 - run only the tracked setup guard in a temporary Git repository.
