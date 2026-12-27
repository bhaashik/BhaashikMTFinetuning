import json
import pytest
from bhaashik.release import release, partition, keys


def row(i, **other):
    r = dict(
        id=str(i),
        source="s" + str(i),
        target="t" + str(i),
        document_id="d" + str(i),
        source_lang="bho_Deva",
        target_lang="hin_Deva",
    )
    r.update(other)
    return r


def test_components_and_reserve():
    rows = [
        row(1, target="café"),
        row(2, source="Cafe\u0301 "),
        row(3, document_id="d2"),
        row(4, target="t3"),
    ] + [row(i) for i in range(5, 10)]
    original = keys(row(10))
    parts, excluded, n = partition(rows, original, {"1": original}, 42, (0.8, 0.1, 0.1))
    assert excluded == ["1", "2", "3", "4"] and n == 5
    assert sum(map(len, parts.values())) == 5
    for bad in [
        rows[:4],
        rows + [row(1)],
        rows + [row("x", document_id="unresolved-x")],
    ]:
        with pytest.raises(ValueError):
            partition(bad, set(), {}, 42, (0.8, 0.1, 0.1))


def test_plan(tmp_path):
    data = tmp_path / "data"
    data.write_text(
        "".join(
            json.dumps(row(i, source_lang="mai_Deva" if i % 2 else "mag_Deva")) + "\n"
            for i in range(40)
        )
    )
    a = release(tmp_path / "a", plans=[data])
    assert a == release(tmp_path / "b", plans=[data])
    assert set((tmp_path / "a").iterdir()) == {tmp_path / "a" / "manifest.json"}
    assert a["audit"]["counts"] == dict(train=32, dev=4, test=4)
    assert all(len(r) == 2 for r in a["routes"].values())
    with pytest.raises(FileExistsError):
        release(tmp_path / "a", plans=[data])
    with pytest.raises(ValueError):
        release(tmp_path / "c", plans=[data], seed=-1)
    with pytest.raises(ValueError):
        release(tmp_path / "c", plans=[data], reserve=[data])
    assert not (tmp_path / "c").exists()


def test_release_requires_review(tmp_path):
    with pytest.raises(FileNotFoundError):
        release(tmp_path / "out", reviews=[("bho_Deva", "hin_Deva", tmp_path)])
    assert not (tmp_path / "out").exists()


def test_pinned_release(tmp_path, monkeypatch):
    # Isolate placement from the strict intake tests.
    import importlib

    module = importlib.import_module("bhaashik.release")
    monkeypatch.setattr(module, "validate_review", lambda *a, **k: None)
    inputs = [row(i) for i in range(12)]
    base = tmp_path / "base"

    def write(file, rows):
        file.write_text("".join(json.dumps(r) + "\n" for r in rows))

    write(base, inputs)
    spec = release(tmp_path / "plan", plans=[base])
    (tmp_path / "manifest.json").write_text("{}")

    def run():
        return release(
            tmp_path / "result",
            frozen=tmp_path / "plan/manifest.json",
            base_sources=[base],
            reviews=[("bho_Deva", "hin_Deva", tmp_path)],
        )

    project = dict(
        originals=inputs,
        rows=[
            dict(id=r["id"], origin=r["id"], status="Approved", source=[], target=[])
            for r in inputs
        ],
    )
    (tmp_path / "review.json").write_text(json.dumps(project))
    train = spec["assignments"]["train"][0]
    dev = spec["assignments"]["dev"][0]
    write(
        tmp_path / "approved.jsonl",
        [dict(r, target="s" + dev) if r["id"] == train else r for r in inputs],
    )
    with pytest.raises(ValueError, match="frozen partition"):
        run()
    write(tmp_path / "approved.jsonl", inputs)
    assert run()["audit"]["counts"] == spec["audit"]["counts"]
    for part, assigned in spec["assignments"].items():
        assert set(assigned) == {
            json.loads(s)["id"]
            for s in (tmp_path / "result" / (part + ".jsonl")).read_text().splitlines()
        }
