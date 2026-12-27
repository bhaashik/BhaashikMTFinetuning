import json

import pytest

from bhaashik.data import file_hash
from bhaashik.review_import import validate_review


def export(folder):
    original = dict(id="one", source="हम", target="मैं", document_id="d")
    row = dict(
        id="one",
        origin="one",
        status="Approved",
        decisions=dict(translation="Approved", sentence="Approved", word="Pending"),
        source=[dict(text="हम", origin="one")],
        target=[dict(text="मैं", origin="one")],
    )
    project = dict(
        format="bhaashik.review/2", originals=[original], rows=[row], history=[]
    )
    counts = dict(
        rows=1, originals=1, approved=1, pending=0, rejected=0, unmatched=0, flagged=0
    )
    for name, obj in [
        ("counts.json", counts),
        ("review.json", project),
        ("sentence-proposals.jsonl", original),
        ("sentence-reviewed.jsonl", row),
        ("approved.jsonl", original),
    ]:
        (folder / name).write_text(json.dumps(obj) + "\n", encoding="utf8")
    for name in ["pending", "rejected", "unmatched", "flagged", "revisions"]:
        (folder / (name + ".jsonl")).touch()
    manifest = dict(
        format="bhaashik.review-export/1",
        counts=counts,
        sha256={p.name: file_hash(p) for p in folder.iterdir()},
    )
    (folder / "manifest.json").write_text(json.dumps(manifest))
    return manifest


def test_review_intake_and_stale_exports(tmp_path):
    manifest = export(tmp_path)
    assert validate_review(tmp_path)["audit"]["counts"] == {"approved": 1}
    path = tmp_path / "approved.jsonl"
    path.write_text(json.dumps(dict(id="one", source="stale", target="data")) + "\n")
    with pytest.raises(ValueError, match="checksum"):
        validate_review(tmp_path)
    manifest["sha256"][path.name] = file_hash(path)
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="disagrees"):
        validate_review(tmp_path)


def test_pending_review_blocks_training(tmp_path):
    manifest = export(tmp_path)
    path = tmp_path / "review.json"
    data = json.loads(path.read_text())
    data["rows"][0]["decisions"]["translation"] = "Pending"
    path.write_text(json.dumps(data))
    manifest["sha256"][path.name] = file_hash(path)
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Inconsistent"):
        validate_review(tmp_path)


def test_duplicate_documents():
    from bhaashik.review_import import duplicate_documents

    rows = [
        dict(source=a, target=b, document_id=d)
        for d, a, b in [
            ("a", " A", "x"),
            ("b", "A", "x"),
            ("a", "B", "y"),
            ("b", "B", "y"),
            ("c", "A", "x"),
        ]
    ]
    assert duplicate_documents(rows) == [["a", "b"]]
    rows[1]["source_lang"] = "bho_Deva"
    assert not duplicate_documents(rows)


def test_warning_provenance(tmp_path):
    manifest = export(tmp_path)
    for name in ("review.json", "sentence-proposals.jsonl"):
        path = tmp_path / name
        data = json.loads(path.read_text())
        original = data["originals"][0] if name == "review.json" else data
        original["parallel"] = dict(
            format="bhaashik.parallel/1",
            flags=["direction-reversed", "gap", "unicode", "trace-provisional"],
        )
        path.write_text(json.dumps(data) + "\n")
        manifest["sha256"][name] = file_hash(path)
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    assert validate_review(tmp_path)["approved_proposal_warnings"] == {
        "one": ["direction-reversed", "gap", "trace-provisional"]
    }


def test_quality_gate(tmp_path):
    from bhaashik.review_import import quality_gate

    export(tmp_path)
    with pytest.raises(ValueError, match="language direction"):
        validate_review(tmp_path, strict_languages=("bho", "hin"))
    with pytest.raises(ValueError):
        validate_review(tmp_path, holdouts=[tmp_path / "approved.jsonl"])
    record = dict(id="x", source_lang="bho", target_lang="hin", source="ई", target="यह")
    row = dict(id="x", decisions=dict(translation="Approved", sentence="Approved"))
    edit = dict(
        actor="Reviewer",
        action="Approved",
        before=[dict(id="x", decisions={})],
        after=[row],
    )

    def check(warnings=None):
        quality_gate(dict(history=[edit]), [record], ("bho", "hin"), warnings)

    check()
    with pytest.raises(ValueError):
        check({"x": ["gap"]})
    for actor in ["Anonymous", "automatic · DP minimum 0.5", ""]:
        edit["actor"] = actor
        with pytest.raises(ValueError):
            check()
