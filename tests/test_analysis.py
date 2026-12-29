import pytest

from bhaashik import analysis as a
from bhaashik.data import file_hash
from bhaashik.evaluation import evaluate


def example(i):
    return {
        "id": str(i),
        "source": "six little birds in the tree",
        "target": "six small birds in the tree",
        "prediction": [
            "",
            "six small birds in the tree",
            "four birds in the bush",
            "six little birds in the tree",
        ][i],
        "source_lang": "eng_Latn",
        "target_lang": "hin_Deva",
        "document_id": str(i // 2),
        "domain": "pilot",
    }


def write(path, rows):
    path.write_text("".join(a.encode(r) + "\n" for r in rows), encoding="utf8")
    return path


def test_paired_equivalence(tmp_path):
    rows = [example(i) for i in range(4)]
    p = write(tmp_path / "candidate", rows)
    q = write(
        tmp_path / "baseline", [dict(r, prediction=r["source"]) for r in rows[::-1]]
    )
    reference = evaluate(p, tmp_path / "report", q, samples=21)
    data = a.build(p, q, samples=21)
    s = next(iter(data["routes"].values()))
    assert s["n"] == 4 and s["flags"]["empty"] == 1
    assert s["intervals"]["unit"] == "document"
    for k in ("bleu", "chrfpp"):
        assert s["prediction"][k] == reference["scores"][k]
        assert s["intervals"][k]["delta"] == pytest.approx(
            reference["paired_bootstrap"]["delta_candidate_minus_baseline"][k]["ci95"]
        )
    assert sum(s["outcomes"].values()) == 4
    assert len(s["slices"]["document_id"]) == 2
    write(q, [dict(r, target="mismatch") for r in rows])
    with pytest.raises(ValueError, match="metadata"):
        a.build(p, q)
    write(q, rows[:-1])
    with pytest.raises(ValueError, match="IDs"):
        a.build(p, q)


def test_signals():
    r = dict(
        example(0),
        target="६ लोग नहीं आए।",
        source="6 people did not come.",
        prediction="6 लोग आए आए",
    )
    flags = a.diagnose(r)
    assert "reference_number_change" not in flags
    assert {"negation_change", "repeated_phrase", "punctuation_change"} <= set(flags)
    assert "low_devanagari" in a.diagnose(example(1))
    assert a.edits("a b c", "a c") == [
        ("same", "a", "a"),
        ("delete", "b", ""),
        ("same", "c", "c"),
    ]
    assert a.edits("a b", "") == [("delete", "a", ""), ("delete", "b", "")]


def test_single_and_tamper(tmp_path):
    p = write(
        tmp_path / "input", [dict(example(0), source="</script><img onerror=alert(1)>")]
    )
    data = a.build(p, samples=2)
    assert "warning" in next(iter(data["routes"].values()))["intervals"]
    assert "</script><img" not in a.render(data)
    out = tmp_path / "a.json"
    a.save(out, a.encode(data))
    assert a.read_report(out)["analysis_id"] == data["analysis_id"]
    with pytest.raises(FileExistsError):
        a.save(out, "new")
    out.write_text(a.encode(dict(data, rows=[])))
    with pytest.raises(ValueError, match="checksum"):
        a.read_report(out)
    with pytest.raises(ValueError, match="positive"):
        a.build(p, samples=0)


def test_mixed_docs(tmp_path):
    rows = [example(0), example(1)]
    del rows[0]["document_id"]
    with pytest.raises(ValueError, match="document_id"):
        a.build(write(tmp_path / "p", rows), samples=2)


def test_reviews(tmp_path):
    data = a.build(write(tmp_path / "p", [example(i) for i in range(4)]), samples=3)
    item = {
        "id": "0",
        "adequacy": 1,
        "fluency": 1,
        "correction": "",
        "notes": "",
        "issues": [
            {
                "category": "Omission",
                "severity": "Major",
                "side": "target",
                "span": "birds",
            }
        ],
    }
    review = {
        "format": "bhaashik.review/1",
        "analysis_id": data["analysis_id"],
        "reviewer": "A",
        "items": [item, dict(item, id="1", adequacy=5, fluency=5, issues=[])],
    }
    f, g = tmp_path / "A", tmp_path / "B"
    f.write_text(a.encode(review))
    g.write_text(a.encode(dict(review, reviewer="B", items=[dict(item, issues=[])])))
    report = a.reviews(data, [f, g])
    comp = report["comparisons"][0]
    assert comp["worst_severity"]["agreement"] == 0
    assert comp["adjudicate"] == ["0"] and comp["adequacy"]["kappa"] is None
    assert a.kappa([(1, 1), (2, 2)])["kappa"] == 1
    with pytest.raises(ValueError, match="distinct"):
        a.reviews(data, [f, f])
    for bad in (
        dict(review, analysis_id="changed"),
        dict(review, items=[item, item]),
        dict(review, items=[dict(item, fluency=9)]),
    ):
        g.write_text(a.encode(bad))
        with pytest.raises(ValueError):
            a.reviews(data, [g])


def test_run_integrity(tmp_path):
    folder = tmp_path / "mai_Deva"
    folder.mkdir()
    rows = [dict(example(i), source_lang="mai_Deva") for i in range(4)]
    p = write(folder / "nllb.jsonl", rows)
    entry = {"sha256": file_hash(p), "status": "native", "processor_source": "mai_Deva"}
    report = {
        "format": "bhaashik.baselines/1",
        "split": "dev",
        "cohort": "fixture",
        "pending": True,
        "beams": 4,
        "batch_size": 4,
        "max_tokens": 128,
        "routes": {
            "mai_Deva": {"input_sha256": "input", "rows": 4, "systems": {"nllb": entry}}
        },
    }
    out = tmp_path / "report.json"
    out.write_text(a.encode(report))
    data = a.build(tmp_path, system="nllb", samples=2)
    assert data["system"]["routes"]["mai_Deva"]["status"] == "native"
    entry["status"] = "proxy"
    out.write_text(a.encode(report))
    with pytest.raises(ValueError, match="proxy"):
        a.build(tmp_path, system="nllb")
    entry["status"] = "native"
    out.write_text(a.encode(report))
    p.write_text("tamper")
    with pytest.raises(ValueError, match="checksum"):
        a.build(tmp_path, system="nllb")
