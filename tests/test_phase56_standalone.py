"""Exercise the standalone cells without hosted accounts or model downloads."""

import json
from pathlib import Path
import sys
from types import SimpleNamespace
import zipfile

import pytest

CELLS = [
    "".join(c["source"])
    for c in json.loads(
        (Path(__file__).parents[1] / "notebooks/Phase56.ipynb").read_bytes()
    )["cells"]
]


def configure(tmp_path, monkeypatch, host):
    cuda = SimpleNamespace(is_available=lambda: True, get_device_name=lambda: "fixture")
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HF_TOKEN", "fixture")
    ns = {}
    config = CELLS[2].replace("HOST = 'auto'", f"HOST = {host!r}")
    if host in ("colab", "kaggle"):
        config = config.replace("WORK_DIR = ''", "WORK_DIR = 'custom'")
    exec(config, ns)
    return ns


@pytest.mark.parametrize(
    "host,marker",
    [
        ("colab", "COLAB_GPU"),
        ("kaggle", "KAGGLE_KERNEL_RUN_TYPE"),
        ("lightning", "LIGHTNING_CLOUD_PROJECT_ID"),
        ("local", None),
    ],
)
def test_host_and_archive(tmp_path, monkeypatch, host, marker):
    ns = configure(tmp_path, monkeypatch, host)
    assert ns["detect_host"]({marker: "1"} if marker else {}, lambda p: False) == host
    assert "HF_TOKEN" not in ns["env"]
    assert ns["work"] == (
        tmp_path / "custom"
        if marker in ("COLAB_GPU", "KAGGLE_KERNEL_RUN_TYPE")
        else tmp_path
    )
    exec(CELLS[4].split("data = locate()")[0], ns)
    if host in ("local", "lightning"):
        (tmp_path / "bmm-dev.zip").write_bytes(b"wrong")
        with pytest.raises(ValueError, match="integrity"):
            ns["locate"]()
    exec(CELLS[9].split("result = archive()")[0], ns)
    for model in ("copy", "nllb", "indictrans2"):
        folder = ns["out"] / model
        folder.mkdir()
        (folder / "report.json").write_text("{}")
        (folder / "weights.bin").write_bytes(b"private")
        result = ns["archive"]()
        suffix = "complete" if model == "indictrans2" else "partial"
        assert result.name == f"phase56-{host}-trial-01-{suffix}.zip"
    with zipfile.ZipFile(result) as z:
        assert sorted(z.namelist()) == [
            "copy/report.json",
            "indictrans2/report.json",
            "nllb/report.json",
        ]


def test_no_cpu_fallback(monkeypatch):
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)),
    )
    with pytest.raises(AssertionError, match="GPU"):
        exec(CELLS[2], {})
