"""Common Lightning workflow. All test data and checkpoints live under the private lab."""

import argparse
import datetime
import fcntl
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
REPOS = {
    "BhaashikPyAlign": (
        "refactor/reconcile-pyalign",
        "6a301b9e0963325f3283b94d069eaa2d6c0b7e64",
        "09daab28891aa0840e80016cae9799ba732372ff",
    ),
    "BhaashikEmbedAlign": (
        "refactor/corpus-alignment",
        "a99cd8b6cdd754ce089bda597fc12557b5647bac",
        "fbba3d02de9c7420eac3b6a0f2501fd4a165d9f4",
    ),
    "BhaashikMTFinetuning": (
        "refactor/parallel-data",
        "7b1fb602e16d6fd91d981fa0fb2fae1da084aeeb",
        "043728a102a5bb675a8ba8f89460fb68f52703ea",
    ),
}
KEYS = [
    "C01",
    "C02",
    "C03",
    "C04",
    "C05",
    "C10",
    "C11",
    "C12",
    "C13",
    "C14",
    "G01",
    "G02",
    "G03",
    "G04",
    "G05",
    "G06",
]
PROJECTS = ["PyAlign", "EmbedAlign", "MT"]


def require(test, msg):
    if not test:
        raise ValueError(msg)


def now():
    return datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")


def load(p):
    return json.loads(p.read_text())


def write(path, data):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


def outside(p):
    require(
        not any(
            (a / ".git").is_file() or (a / ".git/HEAD").is_file()
            for a in [p, *p.parents]
        ),
        "Choose private persistent storage outside Git.",
    )


def revisions(lab):
    outside(lab)
    versions = {}
    for name, (branch, base, main) in REPOS.items():
        r = lab / name

        def git(*cmd, r=r):
            return subprocess.check_output(["git", "-C", r, *cmd], text=True).strip()

        require((r / ".git").exists(), f"Missing {name}. Use setup.sh clone first.")
        head = git("rev-parse", "HEAD")
        require(
            git("branch", "--show-current") == branch
            and git("rev-parse", "origin/" + branch) == head,
            f"{name}: wrong branch or unsynced checkout. Check git status and fetch origin.",
        )
        require(
            not git("status", "--porcelain"),
            f"{name}: preserve changes and use a clean checkout.",
        )
        require(
            git("rev-parse", "origin/main") == main,
            f"{name}: main changed. Repeat D01 before updating the baseline.",
        )
        git("merge-base", "--is-ancestor", base, head)
        git(
            "diff",
            "--quiet",
            base,
            head,
            "--",
            ".",
            *[
                ":(exclude)" + p
                for p in (
                    "README.md",
                    "HANDOFF.md",
                    "docs/lightning-checklist.md",
                    "docs/lightning-checklist-interactive.html",
                    "scripts/lightning/cpu.py",
                    "scripts/lightning/gpu.py",
                    "scripts/lightning/runner.py",
                    "scripts/lightning/setup.sh",
                    "scripts/lightning/dashboard_check.py",
                    "scripts/lightning/notebooks.py",
                    "scripts/lightning/probe.py",
                    "scripts/lightning/verify_zip.py",
                    "scripts/lightning/README.md",
                    "scripts/lightning/selftest.py",
                )
            ],
        )
        # Accept only matching copies of reviewed executable helpers.
        tools = r / "scripts" / "lightning"
        if tools.exists():
            for filename in (
                "setup.sh",
                "cpu.py",
                "gpu.py",
                "runner.py",
                "probe.py",
                "dashboard_check.py",
                "notebooks.py",
                "verify_zip.py",
                "selftest.py",
            ):
                require(
                    (tools / filename).read_bytes() == (TOOLS / filename).read_bytes(),
                    f"{name}: mismatched {filename}. Use one reviewed toolkit revision across all checkouts.",
                )
        git("diff", "--check", "origin/main...HEAD")
        versions[name] = head
    return versions


def empty():
    d = {"version": "bhaashik-lightning-1", "session": "", "saved": now()}
    for k in KEYS + PROJECTS:
        d[k] = "Pending"
        d[k + "-note"] = ""
    for k, n in {
        "C01": "Confirm Studio privacy, billing, idle timeout and storage.",
        "G01": "Approve quote and select a single GPU.",
        "G05": "Only with explicit authorization run R1 manually. Never train on R1.",
        "G06": "Confirm shutdown and billing in Lightning, including after errors.",
    }.items():
        d[k + "-note"] = n
    return d


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def snapshot(folder):
    require(folder.is_dir(), "Restore the original run folder.")
    items = list(folder.rglob("*"))
    require(
        not any(p.is_symlink() for p in [folder, *items]),
        "Unexpected symlink in training folder.",
    )
    return {str(p.relative_to(folder)): digest(p) for p in items if p.is_file()}


def verify(folder, device):
    m = load(folder / "adapted/run_manifest.json")
    t = load(folder / "adapted/checkpoints/checkpoint-72/trainer_state.json")
    require(
        t["global_step"] == 72 and math.isfinite(m["dev"]["eval_loss"]),
        "Expected step 72 and finite dev loss.",
    )
    require(
        m["device"] == device and m["data"]["counts"] == {"train": 12, "dev": 2},
        "Device or split mismatch.",
    )
    require(
        str(m["config"]["resume_from_checkpoint"]).endswith("checkpoint-6"),
        "Unexpected starting step.",
    )
    n, total = m["trainable_parameters"], m["total_parameters"]
    require(
        0 < n <= total and (n < total) == folder.name.startswith("toy-lora-"),
        "Unexpected trainable parameter count.",
    )
    (e,) = folder.glob("evaluation-*")
    s = load(e / "metrics.json")
    require(
        s["n"] == s["paired_bootstrap"]["units"] == 2
        and s["paired_bootstrap"]["unit"] == "document",
        "Expected two test documents.",
    )
    for f in ("candidate", "baseline"):
        require(
            len((e / (f + ".jsonl")).read_text().splitlines()) == 2,
            "Missing model output.",
        )
    return e


class Run:
    def __init__(self, a, kind):
        self.a = a
        self.kind = kind
        self.gpu = kind == "gpu"
        self.lab = a.lab.resolve()
        outside(self.lab)
        require(
            self.lab.is_dir() and re.fullmatch("[a-zA-Z0-9_-]+", a.run),
            "Use an existing LAB and simple run ID.",
        )
        self.py, self.emb, self.mt = [self.lab / r for r in REPOS]
        self.root = self.lab / "private" / "automation" / a.run
        require(
            self.root.resolve() == self.root, "Do not use symlinks for private output."
        )
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.lock = (self.root / "lock").open("a")
        fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.file = self.root / "results.json"
        self.data = load(self.file) if self.file.exists() else empty()
        self.state = self.root / (kind + "-state.json")
        self.dir = self.root / kind
        require(
            not self.dir.is_symlink() and not self.state.is_symlink(),
            "Unexpected run symlink.",
        )
        self.dir.mkdir(exist_ok=True)
        self.key = "G02" if self.gpu else "C02"
        self.env = {
            **os.environ,
            "HF_HUB_OFFLINE": "1",
            "HF_HOME": str(self.root / "hf"),
            "MPLCONFIGDIR": str(self.root / "mpl"),
            "OMP_NUM_THREADS": "1",
            "PYTHONNOUSERSITE": "1",
            "PYTHONPATH": "",
            "PYTHONOPTIMIZE": "",
            "PIP_DISABLE_PIP_VERSION_CHECK": "1",
        }
        self.env.update(
            EMBEDALIGN_SRC=str(self.emb / "src"), MTFINETUNING_SRC=str(self.mt / "src")
        )
        if not self.gpu:
            self.env["CUDA_VISIBLE_DEVICES"] = ""
        self.exe = sys.executable
        self.flags = ["--gpu"] if self.gpu else []
        self.first, self.second = ("lora", "full") if self.gpu else ("full", "lora")
        self.device = "cuda" if self.gpu else "cpu"
        self.log = self.dir / "commands.log"
        require(not self.log.is_symlink(), "Unexpected log symlink.")
        print("Import this file with Load record:", self.file, flush=True)

    def record(self, key, msg, value="PASS"):
        self.data[key] = value
        self.data[key + "-note"] = msg
        self.data["saved"] = now()
        write(self.file, self.data)
        print(key, value, msg, flush=True)

    def cmd(self, *cmd, cwd=None, paths="", name="check", timeout=1800):
        print(self.key, name, flush=True)
        with self.log.open("a") as f:
            print(now(), name, file=f, flush=True)
            p = subprocess.run(
                cmd,
                cwd=cwd or self.dir,
                env={**self.env, "PYTHONPATH": paths},
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                check=False,
                timeout=timeout,
            )
            print(p.stdout, file=f)
        require(
            p.returncode == 0, f"{name} failed. Inspect {self.log} for the first error."
        )
        self.last = p.stdout
        return p.stdout

    def preflight(self):
        if not self.gpu:
            self.record(
                "C02", "Private run folder and atomic result file created outside Git."
            )
        self.key = "G02" if self.gpu else "C03"
        refs = revisions(self.lab)
        refpath = self.root / "refs.json"
        if refpath.exists():
            require(load(refpath) == refs, "Revision changed. Start a new run ID.")
        else:
            write(refpath, refs)
        hostfile = self.root / "host.json"
        if hostfile.exists():
            require(
                load(hostfile) == self.a.host,
                "Do not combine local and Lightning evidence. Use a separate run ID.",
            )
        else:
            write(hostfile, self.a.host)
        self.data["session"] = (
            f"{self.a.host} | Run {self.a.run} | Python {sys.version.split()[0]} | "
            + ", ".join(k + " " + v for k, v in refs.items())
        )
        if not self.gpu:
            self.record(
                "C03",
                "Three clean refactor checkouts match local origin refs and D01 code baselines. Check remote freshness before integration.",
            )
            self.key = "C04"
        else:
            if not shutil.which("nvidia-smi"):
                raise OSError("nvidia-smi missing. Verify GPU allocation and driver.")
            self.cmd("nvidia-smi", name="GPU allocation")
        require(
            sys.version_info[:2] == (3, 12), "Select the Python 3.12 test environment."
        )
        self.cmd(self.exe, "-m", "pip", "check", name="Dependency check")
        import torch

        require(
            torch.__version__.split("+")[0] == "2.6.0",
            "Use the documented PyTorch 2.6 environment.",
        )
        if self.gpu:
            if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
                raise OSError("Select one visible GPU and a compatible CUDA wheel.")
            require(
                torch.ones(4, device="cuda").sum().item() == 4,
                "CUDA tensor test failed.",
            )
            self.hardware = torch.cuda.get_device_name(0)
        else:
            require(
                torch.version.cuda is None, "Use the CPU environment with a CPU wheel."
            )
            self.hardware = "cpu"
        self.packages = hashlib.sha256(
            self.cmd(
                self.exe, "-m", "pip", "freeze", name="Package fingerprint"
            ).encode()
        ).hexdigest()
        self.record(
            self.key,
            f"pip check passed. Torch {torch.__version__}, device {self.hardware}.",
        )

    def align(self):
        self.key = "G03" if self.gpu else "C10"
        self.cmd(
            self.exe,
            TOOLS / "probe.py",
            self.device,
            paths=os.pathsep.join([str(self.py / "src"), str(self.emb / "src")]),
            name="Embedding gradient and tiny BERT word links",
        )
        self.record(
            self.key,
            f"{self.hardware}: loss 1.0, nonzero finite gradient and valid PyAlign link indices.",
        )

    def cli(self):
        self.key = "C05"
        require(
            self.cmd("node", "--version").strip().startswith("v24."),
            "Use Node 24 for review tests.",
        )
        for path in [
            "review/bin/bhaashik-parallel",
            "review/bin/bhaashik-review",
            "cpu/bin/biembed-sentence-align",
            "cpu/bin/bhaashik",
        ]:
            self.cmd(self.lab / path, "--help", name=path)
        menu = self.mt / "scripts/ui/launch.py"
        listing = self.cmd(self.exe, menu, "--list")
        for task in ["propose", "dashboard", "publication"]:
            require(task in listing, "Missing UI task " + task)
            self.cmd(self.exe, menu, task, "--dry-run", name=task + " preview")
        self.cmd(
            self.exe,
            "-m",
            "pytest",
            "-q",
            "tests/test_parallel_exchange.py",
            "-rs",
            cwd=self.py,
            paths=os.pathsep.join(["src", str(self.emb / "src")]),
            name="Three-repository exchange",
        )
        require(
            "1 passed" in self.last,
            "Exchange was skipped. Check Node and sibling paths.",
        )
        if self.a.regression:
            for r, paths in [
                (self.py, "src:" + str(self.emb / "src")),
                (self.emb, "src:" + str(self.py / "src")),
                (self.mt, "src"),
            ]:
                self.cmd(
                    self.exe,
                    "-m",
                    "pytest",
                    "-o",
                    "addopts=",
                    "-q",
                    "-rs",
                    cwd=r,
                    paths=paths,
                    name=r.name + " regressions",
                    timeout=7200,
                )
            self.cmd(
                "node",
                "--test",
                *sorted(self.py.glob("tests/*.test.mjs")),
                cwd=self.py,
                name="Node tests",
            )
        self.record(
            "C05",
            "CLI help, launcher previews and five-row to two-row synthetic exchange passed."
            + (
                " Regression commands passed. Inspect conditional skips in logs."
                if self.a.regression
                else ""
            ),
        )

    def books(self):
        self.key = "G04" if self.gpu else "C11"
        if self.a.skip_notebooks:
            self.record(self.key, "Notebook runs skipped. Execute manually.", "Pending")
            return
        folder = Path(tempfile.mkdtemp(dir=self.dir, prefix="notebooks-"))
        self.cmd(
            self.exe,
            TOOLS / "notebooks.py",
            self.mt,
            self.device,
            cwd=folder,
            name="Isolated notebook kernels",
            timeout=3600,
        )
        for kind in ("full", "lora"):
            (run,) = folder.glob("toy-" + kind + "-*")
            verify(run, self.hardware)
        self.record(
            self.key,
            "Toy03 and Toy04 executed on CUDA. Stop/wake exercise outstanding."
            if self.gpu
            else "Toy01–04 executed in separate CPU kernels. Scores, publication ZIP, trainable weights and step 72 verified.",
            "Pending" if self.gpu else "PASS",
        )

    def train(self, kind, *args):
        return self.cmd(
            self.exe,
            self.mt / "scripts/training_toy.py",
            kind,
            *self.flags,
            *args,
            name=kind + " training",
        )

    def pause(self):
        self.key = "G04" if self.gpu else "C12"
        parent = Path(tempfile.mkdtemp(dir=self.dir, prefix="training-"))
        out = self.train(self.first, "--root", parent, "--pause")
        (r,) = parent.glob("toy-" + self.first + "-*")
        c = r / "adapted/checkpoints/checkpoint-6"
        require(
            "Paused." in out
            and all(
                (c / f).is_file()
                for f in [
                    "optimizer.pt",
                    "scheduler.pt",
                    "rng_state.pth",
                    "trainer_state.json",
                ]
            ),
            "Incomplete checkpoint.",
        )
        write(
            self.state,
            {
                "folder": str(r),
                "files": snapshot(r),
                "hardware": self.hardware,
                "packages": self.packages,
                "stage": "paused",
                "books": not self.a.skip_notebooks,
            },
        )
        self.record(
            self.key,
            "Paused at step 6. Back up the whole private run, stop and wake the same Studio, then resume.",
            "Pending",
        )
        print(
            "Now use Studio controls to stop the machine. Closing this shell does not stop billing."
        )

    def resume(self):
        self.key = "G04" if self.gpu else "C12"
        st = load(self.state)
        r = Path(st["folder"])
        require(
            r.parent.parent == self.dir and r.resolve() == r,
            "Run folder moved. Restore its original path.",
        )
        require(
            st["packages"] == self.packages and st["hardware"] == self.hardware,
            "Restore the original environment and device.",
        )
        require(
            snapshot(r) == st["files"],
            "Checkpoint or training files changed. Restore from your trusted backup.",
        )
        confirmed = self.a.confirm_wake
        if not self.gpu:
            self.record(
                "C12",
                "All saved hashes match. "
                + (
                    "Operator confirmed Studio stop and wake."
                    if confirmed
                    else "Process restart only. Verify a real Studio wake."
                ),
                "PASS" if confirmed else "Pending",
            )
        self.key = "G04" if self.gpu else "C13"
        require(
            "Resuming optimizer step 6 of 72" in self.train(self.first, "--resume", r),
            "Resume step not verified.",
        )
        self.train(self.second, "--root", r.parent)
        for kind in ("full", "lora"):
            (run,) = r.parent.glob("toy-" + kind + "-*")
            e = verify(run, self.hardware)
            if kind == "full":
                evaldir = e
        if self.gpu:
            done = confirmed and st["books"]
            self.record(
                "G04",
                "Both CUDA trainings reached 72 from step 6. "
                + (
                    "Wake confirmed and GPU notebooks passed."
                    if done
                    else "Check Studio wake and GPU notebook parity manually."
                ),
                "PASS" if done else "Pending",
            )
        else:
            self.record(
                "C13",
                "Full and LoRA restored step 6 and reached 72. Finite development loss, expected parameters, splits and two test documents."
                + ("" if confirmed else " Local process restart only."),
            )
            self.report(evaldir)
        st["stage"] = "complete"
        write(self.state, st)

    def report(self, e):
        self.key = "C14"
        ui = self.mt / "scripts/ui/launch.py"
        dashboard = e.parent.parent / "dashboard"
        notes = dashboard.parent / "notes"
        self.cmd(
            self.exe,
            ui,
            "dashboard",
            e / "candidate.jsonl",
            dashboard,
            "--baseline",
            e / "baseline.jsonl",
            "--samples",
            "20",
            "--seed",
            "42",
            name="Paired evaluation",
        )
        self.cmd(
            self.exe,
            ui,
            "publication",
            dashboard / "analysis.json",
            notes,
            "--toy",
            name="Synthetic paper notes",
        )
        for f in ["summary.md", "summary.tex", "scores.png", "signals.png"]:
            require((notes / f).stat().st_size > 0, "Missing report file " + f)
        if shutil.which("pdflatex"):
            for _ in range(2):
                self.cmd(
                    "pdflatex",
                    "-no-shell-escape",
                    "-halt-on-error",
                    "summary.tex",
                    cwd=notes,
                    name="LaTeX",
                )
        (route,) = load(dashboard / "analysis.json")["routes"].values()
        require(route["n"] == 2, "Dashboard dropped a row.")
        for suffix in ["md", "tex"]:
            text = (notes / f"summary.{suffix}").read_text()
            line = next(
                row
                for row in text.splitlines()
                if "Candidate" in row and "Unknown" in row
            )
            require(
                all(
                    format(route["prediction"][k], ".2f") in line
                    for k in ["bleu", "chrfpp", "ter"]
                ),
                "Report scores do not match the dashboard.",
            )
        if self.a.browser:
            self.cmd(
                self.exe,
                TOOLS / "dashboard_check.py",
                dashboard,
                name="Chromium synthetic review",
            )
        print("Open", dashboard / "index.html", "and", notes)
        self.record(
            "C14",
            "Summaries match the two-row dashboard. "
            + (
                "Browser filter and rating export passed. Inspect figures."
                if self.a.browser
                else "Inspect figures and test reviewer export."
            ),
            "Pending",
        )

    def execute(self):
        if self.a.action == "status":
            require(self.file.is_file(), "No results under this run ID.")
            for k in KEYS:
                print(k, self.data[k], self.data[k + "-note"])
            return
        hostfile = self.root / "host.json"
        if hostfile.exists():
            require(
                load(hostfile) == self.a.host,
                "Wrong host label. Use the original --host or a new --run.",
            )
        if self.a.action == "start":
            require(
                not self.state.exists(),
                "Existing checkpoint. Resume it or choose a fresh --run.",
            )
        else:
            require(
                self.state.exists() and load(self.state)["stage"] == "paused",
                "No paused run to resume. Verify LAB and --run.",
            )
        try:
            self.preflight()
            if self.a.action == "resume":
                self.resume()
            else:
                if not self.gpu:
                    self.cli()
                self.align()
                self.books()
                self.pause()
        except Exception as exc:
            blocked = isinstance(exc, OSError)
            self.record(
                self.key,
                (
                    "CUDA preflight unavailable. Verify nvidia-smi, driver, GPU allocation and the CUDA wheel."
                    if self.key == "G02"
                    and blocked
                    and not isinstance(exc, FileNotFoundError)
                    else "Missing prerequisite or inaccessible resource."
                    if blocked
                    else "Validation stopped."
                )
                + " Inspect terminal and private commands.log before retrying.",
                "BLOCKED" if blocked else "FAIL",
            )
            raise


def main(kind):
    os.umask(0o077)
    parser = argparse.ArgumentParser(
        description=f"Lightning {kind.upper()} rehearsal using public synthetic examples. No VM or billing actions.",
        epilog=f'Example: $LAB/{kind}/bin/python {kind}.py start --lab "$LAB" --run trial1. After wake use resume with the same LAB and run ID. Load results.json in docs/lightning-checklist-interactive.html.',
    )
    parser.add_argument("action", choices=["start", "resume", "status"])
    parser.add_argument(
        "--lab",
        type=Path,
        required=True,
        help="Persistent private directory containing the three sibling clones.",
    )
    parser.add_argument(
        "--run",
        default="trial1",
        help="Shared CPU and GPU run identifier (default trial1). Use a new ID for new testing.",
    )
    parser.add_argument(
        "--host",
        choices=["local", "lightning"],
        default="local",
        help="Evidence label only. Defaults to local.",
    )
    parser.add_argument(
        "--confirm-wake",
        action="store_true",
        help="Use only on resume after personally verifying an actual Studio stop and wake.",
    )
    parser.add_argument(
        "--skip-notebooks",
        action="store_true",
        help="Skip notebook execution on start and leave notebook verification pending.",
    )
    if kind == "cpu":
        parser.add_argument(
            "--browser",
            action="store_true",
            help="On CPU resume, also test the local dashboard using installed Playwright Chromium.",
        )
        parser.add_argument(
            "--regression",
            action="store_true",
            help="Also run all Python and Node suites on CPU during start.",
        )
    a = parser.parse_args()
    if a.confirm_wake and (a.host != "lightning" or a.action != "resume"):
        parser.error("Wake confirmation requires resume --host lightning")
    try:
        Run(a, kind).execute()
    except Exception as e:  # noqa: BLE001 - CLI boundary with a nonzero exit.
        print(
            "Stopped:",
            e,
            "\nCheck setup, the active revision and private logs. Preserve existing files. For a new attempt use --run with a different name.",
            file=sys.stderr,
        )
        sys.exit(1)


if __name__ == "__main__":
    print(revisions(Path(sys.argv[1]).resolve()))
