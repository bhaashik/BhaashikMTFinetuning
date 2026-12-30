"""Exercise the public interface using invented translations only."""

import json
import shutil
import subprocess

import pytest

from bhaashik.analysis import build, encode, reviews
from bhaashik.publication import publish


def report(tmp_path, paired=True):
    inputs = []
    for name in ("candidate-secret", "base-secret"):
        path = tmp_path / (name + ".jsonl")
        rows = [
            {
                "id": f"secret-id-{i}",
                "source": "secret-source",
                "target": "private target words here",
                "prediction": "private target words here" if not inputs else "",
                "document_id": f"secret-doc-{i if paired else 0}",
                "source_lang": "eng_Latn",
                "target_lang": "hin_Deva",
            }
            for i in range(3)
        ]
        path.write_text("\n".join(json.dumps(r) for r in rows))
        inputs.append(path)
    data = build(inputs[0], inputs[1] if paired else None, samples=10)
    source = tmp_path / "analysis.json"
    source.write_text(encode(data))
    return source, data


def test_publication_pair(tmp_path):
    source, data = report(tmp_path)
    exports = []
    for rating in [3, 4]:
        reviewer = f"secret-reader-{rating}"
        path = tmp_path / reviewer
        path.write_text(
            json.dumps(
                {
                    "format": "bhaashik.review/1",
                    "analysis_id": data["analysis_id"],
                    "reviewer": reviewer,
                    "items": [
                        {
                            "id": "secret-id-0",
                            "adequacy": rating,
                            "fluency": 5,
                            "notes": "secret-note",
                            "correction": "",
                            "issues": [
                                {
                                    "category": "Omission",
                                    "severity": "Major",
                                    "side": "source",
                                    "span": "secret",
                                }
                            ],
                        }
                    ],
                }
            )
        )
        exports.append(path)
    agreement = tmp_path / "agreement.json"
    agreement.write_text(encode(reviews(data, exports)))
    dest = tmp_path / "notes"
    publish(source, dest, agreement, toy=True)
    for suffix in ("md", "tex"):
        text = (dest / f"summary.{suffix}").read_text()
        for expected in (
            "100.00",
            "Omission",
            "Synthetic practice",
            "Difference",
            "Kappa",
            "scores.png",
            "signals.png",
        ):
            assert expected in text
        assert "secret" not in text and "private target" not in text
    for name in ("scores", "signals"):
        assert (dest / f"{name}.png").read_bytes().startswith(b"\x89PNG")
    if shutil.which("pdflatex"):
        for _ in range(2):
            subprocess.run(
                [
                    "pdflatex",
                    "-no-shell-escape",
                    "-interaction=nonstopmode",
                    "-halt-on-error",
                    "summary.tex",
                ],
                cwd=dest,
                check=True,
                capture_output=True,
                timeout=30,
            )
        assert "Overfull" not in (dest / "summary.log").read_text()


def test_single_and_guards(tmp_path):
    source, _ = report(tmp_path, False)
    dest = tmp_path / "notes"
    publish(source, dest)
    md = (dest / "summary.md").read_text()
    assert "NA | NA" in md and "Difference" not in md
    with pytest.raises(FileExistsError):
        publish(source, dest)
    (tmp_path / ".git").write_text("gitdir: example")
    with pytest.raises(ValueError, match="outside Git"):
        publish(source, tmp_path / "in-repo")


def test_bad_inputs_no_artifacts(tmp_path):
    source, data = report(tmp_path)
    dest = tmp_path / "notes"
    bad = tmp_path / "bad.json"
    bad.write_text(
        json.dumps({"format": "bhaashik.judgments/1", "analysis_id": "wrong"})
    )
    with pytest.raises(ValueError, match="exact analysis"):
        publish(source, dest, bad)
    data["r1"] = True
    source.write_text(encode(data))
    with pytest.raises(ValueError, match="checksum"):
        publish(source, dest)
    assert not dest.exists()
