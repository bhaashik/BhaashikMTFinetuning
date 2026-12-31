"""Small offline checks for the Lightning toolkit. Run with Python 3.12."""

import hashlib
import re
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace

import runner


class ToolkitTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.lab = Path(work.name)
        self.args = SimpleNamespace(
            lab=self.lab, run="test1", action="start", host="local"
        )

    def invocation(self, script, *args):
        return subprocess.run(
            [sys.executable, runner.TOOLS / script, *args],
            cwd=self.lab,
            capture_output=True,
            text=True,
            check=False,
        )

    def test_result_schema(self):
        worksheet = (
            runner.TOOLS.parents[1] / "docs/lightning-checklist-interactive.html"
        )
        html = worksheet.read_text()
        initial = runner.empty()
        self.assertIn(initial["version"], html)
        self.assertEqual(re.findall(r"<h3[^>]*>([CG]\d\d) ", html), runner.KEYS)
        for key in runner.KEYS + runner.PROJECTS:
            self.assertEqual(initial[key], "Pending")
            self.assertIsInstance(initial[key + "-note"], str)

    def test_checkpoint_changes(self):
        p = self.lab / "optimizer.pt"
        p.write_bytes(b"sample")
        snapshot = runner.snapshot(self.lab)
        p.write_bytes(b"altered")
        self.assertNotEqual(runner.snapshot(self.lab), snapshot)
        (self.lab / "link").symlink_to(p)
        with self.assertRaisesRegex(ValueError, "symlink"):
            runner.snapshot(self.lab)

    def test_output_guard(self):
        (self.lab / ".git").write_text("gitdir: fake")
        with self.assertRaisesRegex(ValueError, "outside Git"):
            runner.Run(self.args, "cpu")
        self.assertFalse((self.lab / "private").exists())

    def test_invalid_id(self):
        self.args.run = "../unsafe"
        with self.assertRaisesRegex(ValueError, "run ID"):
            runner.Run(self.args, "gpu")

    def test_retain_cpu_evidence(self):
        cpu = runner.Run(self.args, "cpu")
        try:
            cpu.record("C10", "synthetic")
            runner.write(cpu.root / "host.json", "local")
        finally:
            cpu.lock.close()
        self.args.host = "lightning"
        gpu = runner.Run(self.args, "gpu")
        try:
            with self.assertRaisesRegex(ValueError, "Wrong host"):
                gpu.execute()
            self.assertEqual(runner.load(gpu.file)["C10"], "PASS")
        finally:
            gpu.lock.close()

    def test_wake_requires_attestation_context(self):
        for script in ("cpu.py", "gpu.py"):
            res = self.invocation(script, "resume", "--lab", self.lab, "--confirm-wake")
            self.assertEqual(res.returncode, 2)
            self.assertIn("Wake confirmation", res.stderr)

    def test_missing_repos_stop(self):
        for kind, key in (("cpu", "C03"), ("gpu", "G02")):
            res = self.invocation(kind + ".py", "start", "--lab", self.lab)
            self.assertNotEqual(res.returncode, 0)
            state = runner.load(self.lab / "private/automation/trial1/results.json")
            self.assertEqual(state[key], "FAIL")
            self.assertEqual(state["G05"], "Pending")
            self.assertNotIn(str(self.lab), state[key + "-note"])

    def test_zip_digest_and_role(self):
        p = self.lab / "synthetic.zip"
        with zipfile.ZipFile(p, "w") as z:
            for f in ("summary.md", "summary.tex", "scores.png", "signals.png"):
                z.writestr(f, b"example")
        digest = hashlib.sha256(p.read_bytes()).hexdigest()
        self.assertEqual(
            self.invocation("verify_zip.py", "publication", p, digest).returncode, 0
        )
        self.assertNotEqual(
            self.invocation("verify_zip.py", "paired", p, digest).returncode, 0
        )
        self.assertNotEqual(
            self.invocation("verify_zip.py", "publication", p, "0" * 64).returncode, 0
        )


if __name__ == "__main__":
    unittest.main()
