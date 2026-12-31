# Lightning AI quickstart for all three Bhaashik repositories

Use these scripts once per set of three revisions. They run on Linux in a private Lightning Studio or a local lab. Use the [16-check worksheet](../../docs/lightning-checklist-interactive.html) and [Markdown reference](../../docs/lightning-checklist.md). Only the supplied synthetic lessons and repository fixtures are used by the test runners. The scripts never rent, stop or switch machines, upload results, change Git branches, push or merge. Keep the whole lab and all exports private.

Run one campaign across PyAlign, EmbedAlign and MTFinetuning. Use the same Studio, absolute paths and run ID throughout. Stop on the first error. Only use the hosted flags below on Lightning.

| Stage | When to stop |
|---|---|
| CPU start with regression tests | Wait for the explicit step 6 pause and back up the run. |
| CPU wake and resume | Review both training modes, dashboard and reports before renting a GPU. |
| GPU start | Back up the paused LoRA run before stopping the GPU. |
| GPU wake and resume | Save the combined record, stop compute and verify charges. |
| Local review | Load results, add manual observations and export a separate record. |

## 1. Prepare the CPU machine

Sign in at https://lightning.ai, select your teamspace, create a new private Studio with CPU compute and open a Bash terminal in a private persistent directory outside Git. Check the environment before cloning.

```bash
pwd -P
id -u
git --version
python3.12 --version
python3.12 -m venv --help
node --version
df -h .
```

Stop if the user ID is zero or prerequisites are missing. If uv and nvm are available, use `uv python install 3.12` and `nvm install 24`, then check the commands again. See the [terminal guide](https://github.com/bhaashik/BhaashikMTFinetuning/blob/refactor/parallel-data/docs/lightning-terminal.md) for setup. Confirm access, billing, timeout, storage and your backup location. Use a trusted machine and kernel environment. Use Python 3.12, Git, Node 24 and Bash. Allow access to GitHub and package indexes for setup. Install the optional system TeX and Chromium packages only if you want the extra checks. Never run as root.

### Clone one toolkit and prepare all three projects

Start in a persistent folder **outside Git**. Paste one block at a time and stop on errors. Clone this branch once to supply the toolkit. If already checked out, set TOOLS to the absolute scripts/lightning folder in that clone and LAB to a separate private directory. Use one copy of the toolkit for all three repositories. If the folder already exists, choose a fresh parent directory for this new campaign.

```bash
umask 077
mkdir BhaashikTesting
cd BhaashikTesting
GIT_LFS_SKIP_SMUDGE=1 git clone --branch refactor/parallel-data https://github.com/bhaashik/BhaashikMTFinetuning.git toolkit-source
export TOOLS="$PWD/toolkit-source/scripts/lightning"
export LAB="$PWD/bhaashik-lab"
printf 'TOOLS=%s\nLAB=%s\n' "$TOOLS" "$LAB"
printf 'export TOOLS=%q\nexport LAB=%q\n' "$TOOLS" "$LAB" > restore-paths.sh
chmod 600 restore-paths.sh
pwd -P
```

Save the printed working directory. After each machine change, open Bash **in that directory** before sourcing your own restore file. Leave the toolkit clone and the three test clones in place.

```bash
bash "$TOOLS/setup.sh" clone "$LAB"
bash "$TOOLS/setup.sh" cpu "$LAB"
"$LAB/cpu/bin/python" -m pip check
"$LAB/cpu/bin/python" -c 'import torch; print(torch.__version__, torch.cuda.is_available())'
```

Expect no broken requirements and CPU Torch reporting `False` for CUDA.

Confirm these branches in the Studio file browser or terminal.

| Lab checkout | Expected branch |
|---|---|
| BhaashikPyAlign | `refactor/reconcile-pyalign` |
| BhaashikEmbedAlign | `refactor/corpus-alignment` |
| BhaashikMTFinetuning | `refactor/parallel-data` |

```bash
for repo in BhaashikPyAlign BhaashikEmbedAlign BhaashikMTFinetuning
do
  git -C "$LAB/$repo" status --short --branch
  git -C "$LAB/$repo" log -1 --oneline
done
```

Save the two printed paths privately for use after restarts. The clone command downloads the named refactor branches into sibling directories with Git LFS smudging disabled. Existing clones are checked without pulling. The checks compare local remote-tracking refs. If reusing clones, fetch origin on each before a **new** campaign. The D01 baselines and allowed documentation and helper paths mirror C03. The runner compares executable helpers across checkouts. Review the tools before running them. A code or main change requires a fresh D01 review. Never edit the guard just to get a pass.

The CPU installation creates cpu and review environments. PyAlign is installed separately for CLI testing. Source paths are provided explicitly for cross-repository tests. This avoids collisions between the two bhaashik packages. The test commands invoke the correct Python without activation.

## 2. CPU start and stop

```bash
"$LAB/cpu/bin/python" "$TOOLS/cpu.py" start --lab "$LAB" --host lightning --run studio1 --regression
```

The **--regression** flag includes all three Python suites and PyAlign Node tests. Inspect commands.log for skips. Default checks include the three-repository exchange. **--skip-notebooks** is available for a short diagnostic run and leaves notebook evidence pending. Use a new run ID when returning to full testing.

Expect the five-row pilot to yield two approved translations. Tiny BERT and lexical loss checks use CPU. The runner executes Toy01–04 in fresh kernels and starts a separate full training run that exits at step 6. Wait for the explicit pause message. Back up the **entire** paused run including state files.

```bash
archive="$LAB/studio1-cpu-paused.tar.gz"
tar -czf "$archive" -C "$LAB/private/automation" studio1
tar -tzf "$archive" >/dev/null && echo "Archive readable"
```

Download the archive privately and verify your copy. Leave the original run in place.

### Wake on CPU and resume

Use the Studio controls to stop or sleep the CPU machine. Verify the state, wake the same Studio on CPU and restore the saved paths.

```bash
source ./restore-paths.sh
"$LAB/cpu/bin/python" "$TOOLS/cpu.py" status --lab "$LAB" --run studio1
```

For automated Chromium filtering, rating and JSON export, optionally run the following **before CPU resume**, then append **--browser** to the resume command. Uncomment one option only. Otherwise leave out `--browser` and inspect the dashboard manually.

```bash
# Option A, installed system Chromium
# export BHAASHIK_CHROMIUM="$(command -v chromium)"
# Option B, Playwright-managed browser instead
# "$LAB/cpu/bin/python" -m playwright install chromium
```

Run resume once, only after a real wake.

```bash
"$LAB/cpu/bin/python" "$TOOLS/cpu.py" resume --lab "$LAB" --host lightning --run studio1 --confirm-wake
```

**--confirm-wake** is your statement that a real stop and wake occurred. The script can verify file contents, device, package fingerprint and revisions. It cannot verify the provider controls. For a local rehearsal omit both **--host lightning** and **--confirm-wake** from all commands. Do not reuse a local run ID for hosted testing.

Resume expects the original folder, step 6 checkpoint and unchanged files. Both training modes should reach 72 and retain both test rows. The CPU runner builds the dashboard and both toy publication formats, checks table values and compiles LaTeX twice when pdflatex is on PATH. Open the printed report folders. Verify both figures and review export before marking C14 complete.

```bash
"$LAB/cpu/bin/python" "$TOOLS/cpu.py" status --lab "$LAB" --run studio1
"$LAB/cpu/bin/python" -m json.tool "$LAB/private/automation/studio1/results.json"
```

## 3. Switch to one GPU

First close idle kernels, resolve CPU failures, record your starting credits, review CPU evidence and approve a budget. Use the same Studio machine selector to switch to a single supported GPU (try one L4 24 GB if competitively priced), verify the same persistent mount, restore TOOLS and LAB, then check the driver. The default wheel is PyTorch 2.6 CUDA 12.4. Confirm compatibility with the official PyTorch matrix. If appropriate use CUDA_WHEEL=cu126 before the setup command. Unsupported machines should be stopped promptly.

```bash
source ./restore-paths.sh
nvidia-smi
```

If the correct GPU is visible, install the GPU environment and test a CUDA operation.

```bash
bash "$TOOLS/setup.sh" gpu "$LAB"
"$LAB/gpu/bin/python" - <<'PYGPU'
import torch
assert torch.cuda.is_available() and torch.cuda.device_count() == 1
print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))
x = torch.randn(256, 256, device="cuda")
print((x @ x).sum().item())
PYGPU
```

Expect a device name and a numeric result. Start monitoring with `nvidia-smi -l 2` in another terminal. Then run the following in your original terminal.

```bash
"$LAB/gpu/bin/python" "$TOOLS/gpu.py" start --lab "$LAB" --host lightning --run studio1
```

GPU checks require CUDA, one visible device and a successful tensor test. The runner repeats the two alignment probes, runs Toy03 and Toy04 with CUDA and pauses a separate LoRA run. Record utilization and memory. Wait for the explicit pause before backing up.

```bash
archive="$LAB/studio1-gpu-paused.tar.gz"
tar -czf "$archive" -C "$LAB/private/automation" studio1
tar -tzf "$archive" >/dev/null && echo "Archive readable"
```

Download the archive privately and verify your copy. Leave the original run in place.

### Stop and wake on GPU

Stop the monitor with Ctrl+C. Record credits, back up files and stop the GPU. After wake on the same GPU type, restore both paths again.

```bash
source ./restore-paths.sh
nvidia-smi
"$LAB/gpu/bin/python" "$TOOLS/gpu.py" resume --lab "$LAB" --host lightning --run studio1 --confirm-wake
"$LAB/gpu/bin/python" "$TOOLS/gpu.py" status --lab "$LAB" --run studio1
```

GPU resume checks LoRA recovery and full training. Use the same run ID to retain CPU results. You can run GPU independently after cloning and GPU setup, with CPU checks pending. No CPU fallback is permitted. Even if a command fails, stop paid compute via Studio and verify billing.

## 4. Save and shut down

After the runner exits, inspect the combined CPU and GPU record.

```bash
"$LAB/gpu/bin/python" -m json.tool "$LAB/private/automation/studio1/results.json"
```

```bash
archive="$LAB/studio1-final.tar.gz"
tar -czf "$archive" -C "$LAB/private/automation" studio1
tar -tzf "$archive" >/dev/null && echo "Archive readable"
```

Download the archive privately and verify your copy. Leave the original run in place.

Download `results.json` and the HTML worksheet from the Studio file browser. Verify the copies. Close kernels and monitors, stop the GPU in Studio, check independent jobs and confirm GPU billing has stopped in teamspace usage once it updates. Record elapsed time and credits. Storage can still incur charges. Closing the tab alone leaves compute running.

## 5. Review and export

1. Download `$LAB/private/automation/studio1/results.json` to your computer.
2. Save the [worksheet](../../docs/lightning-checklist-interactive.html) using **Download raw file** on GitHub if you did not download it from Studio.
3. Open the HTML file in a trusted local browser and select **Load record**.
4. Choose the downloaded JSON and confirm. Check the 16 rows and add manual observations.

Use the worksheet from any of the three refactor branches. The original 22-step checklist uses another format. Do not import a Codex run as evidence of a hosted run.

Use **Export record** to save manual edits separately as `studio1-reviewed.json` before closing. Loading another JSON replaces the form. Complete manual entries after the last script, or transfer any earlier notes to the final export. Never replace runner state with a browser export. Log files stay in the cpu and gpu subfolders. Do not publish them.

| Check | Script evidence and remaining judgment |
|---|---|
| C01, G01, G06 | Verify privacy, resources, rates, credits, stop status and independent jobs yourself. |
| C02–C05 | Lab, revisions, environment, help, launcher previews and exchange. Confirm remote editor access if needed. |
| C10–C11 | Synthetic backend and notebook checks. Review outputs in the Studio UI if needed. |
| C12–C13 | Whole lesson hash comparison and actual optimizer resume. Confirm the real wake independently. |
| C14 | Automated score and file checks. Review display, captions and judgments. |
| G02–G04 | CUDA and synthetic training checks. Record observed GPU usage, time and charge. |
| G05 | Follow the authorized R1 protocol in docs/lightning-checklist.md. Use a separate kernel. Do not run all cells automatically. |
| Merge recommendations | Remain pending for human review after D01 and D02. |

G05 integrity helper for a downloaded archive. Use the SHA-256 printed by the original notebook. Replace the example inputs. Roles are trial, single, paired and publication. The helper never extracts files or records a model pass.

```bash
read -r -p "Trusted ZIP path: " ZIP
read -r -p "Notebook SHA-256: " DIGEST
python3.12 "$TOOLS/verify_zip.py" paired "$ZIP" "$DIGEST"
```

## Recovery and safeguards

### Jupyter cannot write to the user directory

If setup stops at `ipykernel install` with a read-only filesystem or permission error, return to the directory containing `restore-paths.sh`. Use this fallback once **before starting the affected phase**. It keeps terminal kernel registration inside the private lab. Studio’s graphical kernel picker may use a different Jupyter directory.

```bash
source ./restore-paths.sh
export JUPYTER_DATA_DIR="$LAB/private/jupyter"
mkdir -p "$JUPYTER_DATA_DIR"
printf 'export JUPYTER_DATA_DIR=%q\n' "$JUPYTER_DATA_DIR" >> restore-paths.sh
```

Repeat the failed setup command for CPU or GPU. Source the updated restore file after each restart. Never rerun setup for a paused training environment.

### Other issues

- Missing executable or import failure — confirm the exact environment path and run setup for that device. For Node use version 24. Avoid system-site packages.
- Wrong checkout — preserve the current lab and check Git status, local tracking refs and reviewed revisions. Recreate a clean lab if necessary.
- Checkpoint mismatch — do not bypass checks or deserialize untrusted files. Recover the original trusted folder and state together. Hashes detect accidental changes, not malicious replacements.
- Unexpected exit — inspect the last step and private commands.log. A restart during optimization may leave a changed training folder. Restore a pristine paused backup before retrying, or use a new --run. Never change packages between pause and resume.
- Each completed check writes atomic JSON. Concurrent writers for the same ID are blocked. A validation failure stops the phase. A setup failure before running Python may have no result file.
- GPU absent or out of memory — check the driver, visible devices, wheel and other kernels. Stay on CPU until the issue is resolved. No test authorizes paid usage or model access.

Use **bash setup.sh --help**, **python3.12 cpu.py --help** or **python3.12 gpu.py --help** for command options.

## Maintainer checks

Run `python3.12 scripts/lightning/selftest.py` from the repository root. The tests need no GPU or corpus. Keep the helper files identical across the three branches. Review C03 again before changing its path list.
