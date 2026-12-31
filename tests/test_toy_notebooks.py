"""Run the beginner examples without installing packages or loading a model."""

import json
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).parents[1]


def lesson(name):
    path = ROOT / "notebooks" / f"{name}.ipynb"
    scope = {}
    for cell in json.loads(path.read_bytes())["cells"]:
        if cell["cell_type"] == "code":
            assert cell["outputs"] == [] and cell["execution_count"] is None
            exec("".join(cell["source"]), scope)  # noqa: S102 - repository teaching examples
    return scope


def test_translation_lesson(tmp_path, monkeypatch):
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    ns = lesson("Toy01-Translation")
    for stage, expected in [("before", 2), ("after", 3)]:
        assert sum(r["prediction"] == r["target"] for r in ns[stage]) == expected
    ns["phrasebook"]["The shop is open today."] = "दुकान आज खुली है।"
    assert all(r["prediction"] == r["target"] for r in ns["evaluate"]())


def test_review_lesson(tmp_path, monkeypatch):
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    ns = lesson("Toy02-ErrorReview")
    for name in [
        "analysis.py",
        "analysis.html",
        "publication.py",
        "evaluation.py",
        "data.py",
    ]:
        assert (ns["pkg"] / name).read_bytes() == (
            ROOT / "src/bhaashik" / name
        ).read_bytes()
    with ZipFile(ns["publication_zip"]) as z:
        assert set(z.namelist()) == {
            "summary.md",
            "summary.tex",
            "scores.png",
            "signals.png",
        }
        assert b"Synthetic practice" in z.read("summary.md")
        assert b"Interrater agreement" in z.read("summary.tex")
        assert b"bus1" not in z.read("summary.md")
    assert ns["agreement"]["comparisons"][0]["adjudicate"] == ["bus1"]
    assert "reference_number_change" in ns["data"]["rows"][0]["flags"]
    assert ns["scores"]["prediction"]["exact"] == 3
    ns["candidate"][0] = ns["examples"][0][-1]
    fixed = ns["write_predictions"]("fixed", ns["candidate"])
    output = ns["work"] / "fixed.json"
    ns["run_tool"]("evaluate", fixed, output, "--samples", "20")
    assert (
        "reference_number_change"
        not in json.loads(output.read_bytes())["rows"][0]["flags"]
    )
    same = ns["practice_review"]("C", 2)
    summary = ns["work"] / "same.json"
    ns["run_tool"]("reviews", ns["analysis_file"], summary, ns["review_files"][0], same)
    assert not json.loads(summary.read_bytes())["comparisons"][0]["adjudicate"]
