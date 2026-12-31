"""Test the notebook lessons across real CPU process boundaries."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("mode", ["full", "lora"])
def test_training_lesson(mode, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from build_training_toys import build

    name, generated = build(mode == "lora")
    assert generated == json.loads(
        (ROOT / "notebooks" / (name + ".ipynb")).read_text(encoding="utf8")
    )

    def run(*args):
        return subprocess.run(
            [sys.executable, str(ROOT / "scripts/training_toy.py"), mode, *args],
            cwd=tmp_path,
            env={
                **os.environ,
                "HF_HUB_OFFLINE": "1",
                "CUDA_VISIBLE_DEVICES": "",
                "PYTHONPATH": "",
            },
            check=True,
            capture_output=True,
            text=True,
            timeout=240,
        ).stdout

    assert "Paused." in run("--root", str(tmp_path), "--pause")
    folder = next(tmp_path.glob("toy-*"))
    checkpoint = folder / "adapted/checkpoints/checkpoint-6"
    assert (checkpoint / "optimizer.pt").is_file()
    assert not (folder / "adapted/run_manifest.json").exists()
    assert "Resuming optimizer step 6 of 72" in run("--resume", str(folder))
    manifest = json.loads((folder / "adapted/run_manifest.json").read_text())
    assert manifest["device"] == "cpu"
    assert manifest["config"]["resume_from_checkpoint"] == str(checkpoint)
    assert manifest["data"]["counts"] == {"train": 12, "dev": 2}
    assert (manifest["trainable_parameters"] < manifest["total_parameters"]) == (
        mode == "lora"
    )
    scores = json.loads(next(folder.glob("evaluation-*/metrics.json")).read_text())
    assert scores["n"] == scores["paired_bootstrap"]["units"] == 2
    assert scores["paired_bootstrap"]["unit"] == "document"
