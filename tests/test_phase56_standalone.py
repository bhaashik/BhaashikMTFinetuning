"""Exercise the standalone cells without hosted accounts or model downloads."""

import json
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture(params=["", "-r1"], ids=["historical", "R1"])
def notebook(request):
    suffix = request.param
    path = Path(__file__).parents[1] / "notebooks" / f"Phase56{suffix.upper()}.ipynb"
    cells = json.loads(path.read_bytes())["cells"]
    for cell in cells:
        if cell["cell_type"] == "code":
            assert not cell["outputs"] and cell["execution_count"] is None
            compile("".join(cell["source"]), str(path), "exec")
    return suffix, ["".join(cell["source"]) for cell in cells]


def configure(tmp_path, monkeypatch, host, cells):
    cuda = SimpleNamespace(is_available=lambda: True, get_device_name=lambda: "fixture")
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HF_TOKEN", "fixture")
    ns = {}
    config = cells[2].replace("HOST = 'auto'", f"HOST = {host!r}")
    if host in ("colab", "kaggle"):
        config = config.replace("WORK_DIR = ''", "WORK_DIR = 'custom'")
    exec(config, ns)  # noqa: S102 - execute repository test fixtures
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
def test_host_and_archive(tmp_path, monkeypatch, host, marker, notebook):
    suffix, cells = notebook
    ns = configure(tmp_path, monkeypatch, host, cells)
    assert ns["detect_host"]({marker: "1"} if marker else {}, lambda p: False) == host
    assert "HF_TOKEN" not in ns["env"]
    assert ns["work"] == (
        tmp_path / "custom"
        if marker in ("COLAB_GPU", "KAGGLE_KERNEL_RUN_TYPE")
        else tmp_path
    )
    exec(cells[4].split("data = locate()")[0], ns)  # noqa: S102 - execute repository test fixtures
    if host in ("local", "lightning"):
        (tmp_path / f"bmm-dev{suffix}.zip").write_bytes(b"wrong")
        with pytest.raises(ValueError, match="integrity"):
            ns["locate"]()
    exec(cells[9].split("result = archive()")[0], ns)  # noqa: S102 - execute repository test fixtures
    for model in ("copy", "nllb", "indictrans2"):
        folder = ns["out"] / model
        folder.mkdir()
        (folder / "report.json").write_text("{}")
        (folder / "weights.bin").write_bytes(b"private")
        result = ns["archive"]()
        label = "complete" if model == "indictrans2" else "partial"
        assert result.name == f"phase56{suffix}-{host}-trial-01-{label}.zip"
    with zipfile.ZipFile(result) as z:
        assert sorted(z.namelist()) == [
            "copy/report.json",
            "indictrans2/report.json",
            "nllb/report.json",
        ]


def test_no_cpu_fallback(monkeypatch, notebook):
    _, cells = notebook
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)),
    )
    with pytest.raises(AssertionError, match="GPU"):
        exec(cells[2], {})  # noqa: S102 - execute repository test fixtures


def test_private_workdir_before_trial(tmp_path, monkeypatch, notebook):
    _, cells = notebook
    (tmp_path / ".git").write_text("gitdir: example")
    with pytest.raises(ValueError, match="outside Git"):
        configure(tmp_path, monkeypatch, "lightning", cells)
    assert not list(tmp_path.glob("phase56*"))
