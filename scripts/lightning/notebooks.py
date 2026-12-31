"""Run pristine synthetic lessons using separate kernels from this interpreter."""

import json
import os
import sys
import zipfile
from pathlib import Path

import nbformat
from nbclient import NotebookClient

root, device = Path(sys.argv[1]), sys.argv[2]
spec = Path.cwd() / "jupyter/kernels/bmmtest"
spec.mkdir(parents=True, exist_ok=True)
(spec / "kernel.json").write_text(
    json.dumps(
        {
            "argv": [
                sys.executable,
                "-m",
                "ipykernel_launcher",
                "-f",
                "{connection_file}",
            ],
            "display_name": "BMM test",
            "language": "python",
        }
    )
)
os.environ.update(
    JUPYTER_PATH=str(spec.parent.parent),
    JUPYTER_RUNTIME_DIR=str(Path.cwd() / "runtime"),
    IPYTHONDIR=str(Path.cwd() / "ipython"),
)
for i in range(3 if device == "cuda" else 1, 5):
    (path,) = (root / "notebooks").glob(f"Toy0{i}*.ipynb")
    print("Running", path.name, flush=True)
    nb = nbformat.read(path, 4)
    if i >= 3:
        nb.cells.insert(
            0,
            nbformat.v4.new_code_cell(
                f"_toy_gpu={device == 'cuda'}; _toy_root={str(Path.cwd())!r}"
            ),
        )
    NotebookClient(nb, kernel_name="bmmtest", timeout=600).execute()
    text = "\n".join(
        o.get("text", "")
        for c in nb.cells
        for o in c.get("outputs", [])
        if o.get("name") == "stdout"
    )
    if i == 1:
        assert "50%" in text and "75%" in text
    if i == 2:
        assert "3 out of 4" in text and "bus1" in text
        z = next(
            l.removeprefix("Publication ZIP ")
            for l in text.splitlines()
            if l.startswith("Publication ZIP ")
        )
        with zipfile.ZipFile(z) as archive:
            assert archive.testzip() is None and {
                "summary.md",
                "summary.tex",
                "scores.png",
                "signals.png",
            } <= {Path(n).name for n in archive.namelist()}
    if i >= 3:
        assert "Resuming optimizer step 6 of 72" in text and "Detailed metrics" in text
    print("Passed", path.name, flush=True)
