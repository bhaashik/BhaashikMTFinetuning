"""The offline kit must work without the checkout or any private input."""

import io
import json
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

from bhaashik.analysis import read_report

ROOT = Path(__file__).resolve().parents[1]


def test_portable_analysis_roundtrip(tmp_path):
    def run(*args):
        subprocess.run(
            [sys.executable, "-I", *args],
            cwd=tmp_path,
            check=True,
            capture_output=True,
            timeout=90,
        )

    bundle = tmp_path / "analysis.zip"
    run(ROOT / "scripts/package_analysis.py", bundle)
    tools = {
        "publication",
        "analyze",
        "dashboard",
        "compare-runs",
        "review-stats",
        "visualize",
    }
    modules = {
        "analysis.py",
        "publication.py",
        "analysis.html",
        "__init__.py",
        "data.py",
        "evaluation.py",
    }
    with ZipFile(bundle) as archive:
        assert set(archive.namelist()) == {
            "LICENSE",
            "README.md",
            "publication.md",
            "troubleshooting.md",
            "actions.txt",
            "requirements.txt",
            "launch.py",
            "task.py",
            *(f"{tool}.pyz" for tool in tools),
            *(f"BhaashikMTFinetuning/src/bhaashik/{name}" for name in modules),
        }
        for tool in tools:
            with ZipFile(io.BytesIO(archive.read(f"{tool}.pyz"))) as app:
                assert set(app.namelist()) == {
                    "LICENSE",
                    "__main__.py",
                    *(f"bhaashik/{name}" for name in modules),
                }
                assert b"__ANALYSIS__" in app.read("bhaashik/analysis.html")
        archive.extractall(tmp_path)
    rows = [
        {
            "id": str(i),
            "source": "synthetic input",
            "target": "reference phrase",
            "prediction": "test output",
            "document_id": str(i),
        }
        for i in range(2)
    ]
    (tmp_path / "input.jsonl").write_text(
        "\n".join(map(json.dumps, rows)), encoding="utf8"
    )
    run("analyze.pyz", "input.jsonl", "report.json", "--samples", "3")
    data = read_report(tmp_path / "report.json")
    run("visualize.pyz", "report.json", "report.html")
    html = (tmp_path / "report.html").read_text(encoding="utf8")
    assert data["analysis_id"] in html
    assert "__ANALYSIS__" not in html
    run("publication.pyz", "report.json", "notes", "--toy")
    assert (tmp_path / "notes/summary.tex").is_file()
    assert "Synthetic practice" in (tmp_path / "notes/summary.md").read_text()
