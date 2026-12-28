"""No model, network, sibling checkout or private data required."""

import os
import subprocess
import sys
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

UI = Path(__file__).resolve().parents[1] / "scripts" / "ui"


def call(*args, script=UI / "launch.py", stdin="", **env):
    return subprocess.run(
        [sys.executable, str(script), *map(str, args)],
        env={**os.environ, **env},
        input=stdin,
        capture_output=True,
        check=False,
        text=True,
        timeout=30,
    )


def test_export_standalone_and_preview(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(UI))
    import launch
    import task

    actions = task.catalog()
    folder = tmp_path / "tools"
    launch.export(actions, folder)
    assert len(list(folder.glob("*.py"))) == len(actions)
    for key, action in actions.items():
        namespace = {
            "__file__": str(folder / ("run_" + key + ".py")),
            "__name__": "fixture",
        }
        exec(Path(namespace["__file__"]).read_text(encoding="utf8"), namespace)  # noqa: S102 - execute repository test fixtures
        assert namespace["ACTION"] == action
        with redirect_stdout(StringIO()) as output:
            assert namespace["main"](["--help"]) == 0
        assert "Example" in output.getvalue() and action[-1] in output.getvalue()
    assert call("--export", folder).returncode != 0
    result = call("--dry-run", "two words.zip", "out", script=folder / "run_gpu.py")
    assert result.returncode == 0 and "'two words.zip'" in result.stdout


def test_filter_and_typo():
    result = call("--list", "mt gpu")
    assert "portable copy" in result.stdout and "embed " not in result.stdout
    assert "prepare" in call("prepar").stderr


def test_cancel_and_bad_quotes(tmp_path):
    assert call("prepare", "--guide", stdin="b\n").returncode == 0
    result = call("prepare", "--guide", stdin='c\n"missing\n')
    assert result.returncode == 2 and "Hint for prepare" in result.stderr
    result = call("verify-r1", "--guide", stdin="f\nmissing.zip\n\nn\n")
    assert result.returncode == 0 and "Run now?" in result.stdout


def test_bad_archive(tmp_path):
    bad = tmp_path / "fake.zip"
    bad.write_bytes(b"wrong")
    result = call("verify-r1", bad)
    assert result.returncode == 2
    assert "checksum mismatch" in result.stderr


def test_backend_failure_and_argument_boundaries(tmp_path):
    root = tmp_path / "fake mt"
    pkg = root / "src" / "bhaashik"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").touch()
    (pkg / "gpu_experiments.py").write_text(
        'import sys\nprint(repr(sys.argv[1:]))\nprint("CUDA failure", file=sys.stderr)\nsys.exit(7)\n'
    )
    arg = str(tmp_path / "file with spaces;echo do-not-execute")
    result = call(
        "gpu", arg, "out", BHAASHIK_MT_ROOT=str(root), BHAASHIK_MT_PYTHON=sys.executable
    )
    assert result.returncode == 7
    assert repr([arg, "out"]) in result.stdout
    assert "CUDA failure" in result.stderr and "Hint for gpu" in result.stderr


def test_configuration_error(tmp_path):
    result = call("gpu", "--doctor", BHAASHIK_MT_ROOT=str(tmp_path))
    assert result.returncode == 2 and "BHAASHIK_MT_ROOT" in result.stderr


def test_replay_rejects_repository_and_existing_output(tmp_path):
    script = UI.parent / "rebuild_r1.py"
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / ".git").write_text("gitdir: checkout")
    result = call(tmp_path, repo / "private", script=script)
    assert result.returncode == 2 and "outside Git" in result.stderr
    assert not (repo / "private").exists()
    for rel in (
        "bhaashik/align/dev_bundle.py",
        "bilingual_embeddings/corpus_repair/trace.py",
    ):
        stub = tmp_path / "src" / rel
        stub.parent.mkdir(parents=True)
        stub.touch()
    result = call(
        tmp_path, tmp_path, "--embed", tmp_path, "--pyalign", tmp_path, script=script
    )
    assert result.returncode == 2 and "fresh output" in result.stderr


def test_r1_verifier_matches_notebook_and_replay(monkeypatch):
    import json

    monkeypatch.syspath_prepend(str(UI))
    monkeypatch.syspath_prepend(str(UI.parent))
    import rebuild_r1

    nb = UI.parents[1] / "notebooks" / "Phase56-R1.ipynb"
    source = "".join(json.loads(nb.read_bytes())["cells"][4]["source"])
    scope = {"Path": Path, "host": "local", "work": Path.cwd()}
    exec(source.split("data = locate()")[0], scope)  # noqa: S102 - execute repository test fixtures
    verifier = (UI / "task.py").read_text()
    assert rebuild_r1.EXPECTED in verifier and rebuild_r1.EXPECTED in source
    assert len(scope["expected"]) == 4
    assert all(digest in verifier for digest in scope["expected"].values())
