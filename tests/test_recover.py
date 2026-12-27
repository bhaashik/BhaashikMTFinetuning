import json
import pytest
from bhaashik.recover import screen, recover
from bhaashik.release import release


def row(n, **items):
    return dict(
        dict(
            id=str(n),
            document_id="d" + str(n),
            source="s" + str(n),
            target="t" + str(n),
            source_lang="mag_Deva",
            target_lang="hin_Deva",
        ),
        **items,
    )


def proposal(n, *docs, **kwargs):
    r = row(n, **kwargs)
    r["recovery"] = dict(
        id=r["id"],
        document_id=r["document_id"],
        documents=[r["document_id"], *docs],
        line=2,
    )
    return r


def test_protection():
    base = [row(i) for i in range(4)]
    plan = {"assignments": {"train": ["0"]}}
    items = [
        proposal(4, "d2"),
        proposal(5, target=" S3 "),
        proposal(6, source="t9"),
        proposal(7, source="s0", target="t0"),
        proposal(8, "d0"),
    ]
    keep, report = screen(base, plan, [row(9)], items)
    assert keep == [items[-1]]
    assert report == {
        "4": "protected",
        "5": "protected",
        "6": "protected",
        "7": "repeat",
    }
    with pytest.raises(ValueError):
        screen(base, plan, [row(0)], items)
    with pytest.raises(ValueError):
        screen(base, plan, [], items + items)


def test_frozen_files(tmp_path):
    def save(name, rows):
        p = tmp_path / name
        p.write_text("".join(json.dumps(r) + "\n" for r in rows))
        return p

    base = [save("base", [row(i) for i in range(6)])]
    hold = [save("hold", [row(9)])]
    release(tmp_path / "baseplan", plans=base, reserve=hold)
    manifest = tmp_path / "baseplan" / "manifest.json"
    files = [
        (
            save("corpus", [row(7, document_id="unresolved-7")]),
            save("trace", [proposal(7)["recovery"]]),
        )
    ]

    def run(name):
        return recover(manifest, base, hold, [], files, tmp_path / name)

    assert run("one") == run("two")
    assert not (tmp_path / "one" / "train.jsonl").exists()
    assert json.loads((tmp_path / "one" / "pending.jsonl").read_text())["id"] == "7"
    save("hold", [row(8)])
    with pytest.raises(ValueError):
        run("three")
    assert not (tmp_path / "three").exists()


def test_reserve_alternative_block_id():
    candidate = proposal(7)
    candidate["recovery"]["member_ids"] = ["7", "8"]
    assert screen([row(0)], {"assignments": {"train": ["0"]}}, [row(8)], [candidate])[
        1
    ] == {"7": "protected"}
