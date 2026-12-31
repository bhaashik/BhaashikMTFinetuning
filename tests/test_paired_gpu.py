import pytest

from bhaashik import gpu_experiments as gpu
from bhaashik.baselines import SOURCES
from bhaashik.data import file_hash, read_jsonl, write_json
from bhaashik.model_comparisons import _write_predictions
from bhaashik.paired_gpu import compare


@pytest.fixture
def trial(tmp_path, monkeypatch, request):
    profile = getattr(request.node, "callspec", None)
    host = profile.params.get("host", "local") if profile else "local"
    monkeypatch.setattr(gpu, "profile", lambda: host)
    root = tmp_path / "inputs"
    hashes = {}
    for src in SOURCES:
        name = src + "-hin_Deva/dev-pending.jsonl"
        path = root / name
        path.parent.mkdir(parents=True)
        _write_predictions(
            [
                {
                    "id": f"{src}-{i}",
                    "document_id": str(i // 2),
                    "source": "one two three four",
                    "target": "five six seven eight",
                    "source_lang": src,
                    "target_lang": "hin_Deva",
                }
                for i in range(4)
            ],
            [""] * 4,
            path,
        )
        hashes[name] = file_hash(path)
    write_json(
        root / "manifest.json",
        {"format": "bhaashik.review-batches/1", "sha256": hashes, "plan_sha256": "a"},
    )
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}")
    (model / "weights.bin").write_bytes(b"fixture")

    def predict(path, out, field):
        rows = read_jsonl(path)
        _write_predictions(rows, [r[field] for r in rows], out)

    monkeypatch.setattr(
        gpu, "runtime", lambda *a: {"device": "fixture", "cuda": "test"}
    )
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
    gpu.experiment(root, left, limit=128, nllb=model)
    gpu.experiment(
        root, right, limit=128, indic=model, proxy="mai_Deva", allow_code=True
    )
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


@pytest.mark.parametrize("suffix", ["", "-R1"])
@pytest.mark.parametrize("host", ["local", "lightning", "colab", "kaggle"])
def test_notebook_review(trial, tmp_path, monkeypatch, suffix, host):
    import hashlib
    import json
    import subprocess
    import sys
    import zipfile
    from pathlib import Path
    from types import SimpleNamespace

    root = Path(__file__).parents[1]
    path = root / "notebooks" / f"Phase56{suffix}.ipynb"
    cells = ["".join(c["source"]) for c in json.loads(path.read_bytes())["cells"]]
    monkeypatch.chdir(tmp_path)
    left, right, _ = trial
    data = tmp_path / "inputs"
    cuda = SimpleNamespace(is_available=lambda: True, get_device_name=lambda: "fixture")
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    ns = {}
    downloads = []
    if host == "colab":
        monkeypatch.setitem(
            sys.modules,
            "google.colab",
            SimpleNamespace(files=SimpleNamespace(download=downloads.append)),
        )
    config = (
        cells[2]
        .replace("HOST = 'auto'", f"HOST = {host!r}")
        .replace("WORK_DIR = ''", f"WORK_DIR = {str(tmp_path)!r}")
    )
    exec(config, ns)  # noqa: S102 - run repository notebook cells
    exec(cells[3], ns)  # noqa: S102 - run repository notebook cells
    out = ns["out"]
    left.rename(out / "nllb")
    right.rename(out / "indictrans2")
    gpu.experiment(data, out / "copy", limit=128)
    manifest = data / "manifest.json"
    expected = json.loads(manifest.read_bytes())["sha256"]
    expected["manifest.json"] = file_hash(manifest)
    models = dict.fromkeys(["nllb", "indictrans2"], str(tmp_path / "model"))
    pinned = {"revisions": dict.fromkeys(models, "model")}
    write_json(out / "revisions.json", pinned)
    ns.update(
        data=data,
        models=models,
        pinned_trial=pinned,
        expected=expected,
        sha=lambda b: hashlib.sha256(b).hexdigest(),
    )
    exec(cells[11], ns)  # noqa: S102 - run repository notebook cells
    for name in ["analysis.py", "analysis.html", "publication.py"]:
        assert (ns["pkg"] / name).read_bytes() == (
            root / "src/bhaashik" / name
        ).read_bytes()
    with pytest.raises(RuntimeError, match="step 7"):
        exec(cells[12], ns)  # noqa: S102 - run repository notebook cells
    ns["APPROVE_INDIC_CODE"] = True
    exec(cells[12], ns)  # noqa: S102 - run repository notebook cells
    assert downloads == ([str(ns["review_zip"])] if host == "colab" else [])
    with zipfile.ZipFile(ns["review_zip"]) as z:
        assert set(z.namelist()) == {
            "analysis.json",
            "index.html",
            "paired.json",
            "revisions.json",
        }
        assert len(json.loads(z.read("paired.json"))["routes"]) == 3
    exec(cells[14], ns)  # noqa: S102 - run repository notebook cells
    exec(cells[16], ns)  # noqa: S102 - exercise embedded publication step
    if host == "colab":
        assert downloads[-1] == str(ns["publication_zip"])
    with zipfile.ZipFile(ns["publication_zip"]) as z:
        assert set(z.namelist()) == {
            "summary.md",
            "summary.tex",
            "scores.png",
            "signals.png",
        }
        assert b"Proxy" in z.read("summary.md")
        assert b"No human assessment supplied" in z.read("summary.md")
        assert b"Synthetic practice" not in z.read("summary.md")
    analysis = ns["checked_analysis"]
    original = analysis.read_bytes()
    analysis.write_bytes(original + b" ")
    with pytest.raises(ValueError, match="Trial or analysis changed"):
        exec(cells[16], ns)  # noqa: S102 - detect replaced inputs
    analysis.write_bytes(original)
    (tmp_path / "model/weights.bin").write_bytes(b"wrong")
    with pytest.raises(subprocess.CalledProcessError):
        ns["analyze_trial"]("nllb")
