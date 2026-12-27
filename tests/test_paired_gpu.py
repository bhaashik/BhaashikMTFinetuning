import pytest
from bhaashik import gpu_experiments as gpu
from bhaashik.baselines import SOURCES
from bhaashik.model_comparisons import _write_predictions
from bhaashik.data import file_hash, read_jsonl, write_json
from bhaashik.paired_gpu import compare


@pytest.fixture
def trial(tmp_path, monkeypatch):
    root = tmp_path / "inputs"
    hashes = {}
    for src in SOURCES:
        name = src + "-hin_Deva/dev-pending.jsonl"
        path = root / name
        path.parent.mkdir(parents=True)
        _write_predictions(
            [
                dict(
                    id=str(i),
                    document_id=str(i // 2),
                    source="one two three four",
                    target="five six seven eight",
                    source_lang=src,
                    target_lang="hin_Deva",
                )
                for i in range(4)
            ],
            [""] * 4,
            path,
        )
        hashes[name] = file_hash(path)
    write_json(
        root / "manifest.json",
        dict(format="bhaashik.review-batches/1", sha256=hashes, plan_sha256="a"),
    )
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}")
    (model / "weights.bin").write_bytes(b"fixture")

    def predict(path, out, field):
        rows = read_jsonl(path)
        _write_predictions(rows, [r[field] for r in rows], out)

    monkeypatch.setattr(gpu, "runtime", lambda *a: dict(device="fixture", cuda="test"))
    monkeypatch.setattr(
        gpu.baselines,
        "translate",
        lambda m, s, t, path, out, **kw: predict(path, out, "source"),
    )
    monkeypatch.setattr(
        gpu.baselines,
        "run_indictrans2_dev",
        lambda path, out, s, t, **kw: predict(path, out, "target"),
    )
    left, right = tmp_path / "left", tmp_path / "right"
    gpu.experiment(root, left, nllb=model)
    gpu.experiment(root, right, indic=model, proxy="mai_Deva", allow_code=True)
    return left, right, tmp_path / "out.json"


def test_paired(trial):
    report = compare(*trial, samples=3)
    for src in SOURCES:
        route = report["routes"][src]
        assert route["indictrans2_status"] == (
            "native" if src == "mai_Deva" else "proxy"
        )
        assert route["units"] == 2 and route["rows"] == 4
        assert route["delta_candidate_minus_baseline"]["bleu"][
            "point"
        ] == pytest.approx(100)
    with pytest.raises(FileExistsError):
        compare(*trial)


@pytest.mark.parametrize(
    "change",
    ["cpu", "report", "prediction", "cohort", "beams", "input", "proxy", "metadata"],
)
def test_reject(trial, change):
    import json

    _, folder, out = trial
    runtime = folder / "runtime.json"
    path = folder / "report.json"
    env = json.loads(runtime.read_bytes())
    report = json.loads(path.read_bytes())
    route = report["routes"]["bho_Deva"]
    pred = folder / "bho_Deva/indictrans2.jsonl"
    if change == "cpu":
        env["device"] = "cpu"
    elif change in ("cohort", "beams"):
        report[change] = "different"
    elif change == "input":
        route["input_sha256"] = "different"
    elif change == "proxy":
        route["systems"]["indictrans2"]["status"] = "native"
    elif change in ("prediction", "metadata"):
        pred.write_bytes(pred.read_bytes().replace(b"one two", b"changed"))
        if change == "metadata":
            route["systems"]["indictrans2"]["sha256"] = file_hash(pred)
    write_json(path, report)
    env["report_sha256"] = "wrong" if change == "report" else file_hash(path)
    write_json(runtime, env)
    with pytest.raises(ValueError):
        compare(*trial, samples=2)
    assert not out.exists()
