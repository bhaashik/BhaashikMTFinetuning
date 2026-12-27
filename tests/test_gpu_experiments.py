import json, zipfile, sys
from pathlib import Path
from types import SimpleNamespace
import pytest
from bhaashik.gpu_experiments import experiment, PROFILES, baselines, runtime


def test_profiles(tmp_path, monkeypatch):
    archive = tmp_path / "data.zip"
    with zipfile.ZipFile(archive, "w") as z:
        hashes = {}
        for src in baselines.SOURCES:
            name = src + "-hin_Deva/dev-pending.jsonl"
            row = dict(
                source_lang=src, target_lang="hin_Deva", source="x", target="y", id=src
            )
            raw = json.dumps(row).encode()
            import hashlib

            hashes[name] = hashlib.sha256(raw).hexdigest()
            z.writestr(name, raw)
        z.writestr(
            "manifest.json",
            json.dumps(
                dict(format="bhaashik.review-batches/1", plan_sha256="a", sha256=hashes)
            ),
        )
    for h in PROFILES:
        dest = tmp_path / h
        report = experiment(archive, dest, host=h)
        assert len(report["routes"]) == 3
        assert json.loads((dest / "runtime.json").read_bytes())["profile"] == h
        with pytest.raises(FileExistsError):
            experiment(archive, dest)
    with zipfile.ZipFile(archive, "a") as z:
        z.writestr("../test.jsonl", "")
    with pytest.raises(ValueError):
        experiment(archive, tmp_path / "bad")
    assert not (tmp_path / "bad").exists()
    cuda = SimpleNamespace(is_available=lambda: False)
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(cuda=cuda, version=SimpleNamespace(cuda="test")),
    )
    with pytest.raises(RuntimeError):
        runtime(True, False)
    assert runtime(True, True)["device"] == "cpu"
    cuda.is_available = lambda: True
    cuda.get_device_name = lambda: "mock"
    assert runtime(True, False)["device"] == "mock"


def test_cells():
    nb = json.loads(
        (Path(__file__).parents[1] / "notebooks/05_bmm_gpu.ipynb").read_bytes()
    )
    for c in nb["cells"]:
        if c["cell_type"] == "code":
            compile("".join(c["source"]), "cell", "exec")
