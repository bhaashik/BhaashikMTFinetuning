# Lightning AI Studio from the terminal

Use a **private Studio** as a Linux workstation. Start on CPU, rehearse
one restart, then pay for a single GPU only when your job is ready.
The commands use Bash from the Studio terminal. No notebook server,
public port, SSH key or root access is needed.

This guide covers `BhaashikMTFinetuning` on `refactor/parallel-data`. For the hosted Phase 5.6
notebook see [the four-host guide](phase56-colab-kaggle.md). Phase 5.6
performs **inference** on pending development data. Its archives cannot
resume optimization. Training below uses invented examples or a separately
authorized, reviewed training release. Never use the private R1 bundle as
training data.

## 1. Choose the machine and budget

For paid use, start with **one L4 with 24 GB** if offered at a competitive
rate. Its extra memory gives LoRA more room than a 16 GB T4. For occasional
inference or an initial small batch, price a T4 first. These are starting
points, not measured Lightning benchmarks or guaranteed capacity.

| Work | Suggested first choice | When to change |
|---|---|---|
| Setup, audits, Toy01–04, analysis, reviewer statistics and writing | Small CPU machine, roughly 2–4 vCPU and 8–16 GB RAM if offered | Increase RAM for large corpora or package installation. Keep CPU for idle development. |
| Phase 5.6 or one-model translation | T4 16 GB or similarly priced single GPU | Compare with L4 if generation is slow or the trial exceeds available memory. |
| NLLB distilled 600M LoRA | L4 or A10G class, 24 GB, batch 1 | Try a short separate pilot. Reduce sequence length only in a new training experiment. |
| Full 600M adaptation, long inputs or persistent memory failures | Price a single 40 GB or larger GPU | Check peak memory and throughput first. Avoid paying for multiple GPUs with the single-device recipe. |

Check [Lightning pricing](https://lightning.ai/pricing) and the quote for
your actual teamspace, region and machine. Machine names, controls and
rates vary. The figures below are illustrative. No live rate or available
credit balance is assumed.

1. Sign in at [Lightning](https://lightning.ai/), select the correct team
   and inspect billing, remaining credits, their expiration, payment method,
   overages, storage fees and any team limits. Ask the team owner if the
   selector is locked. A paid membership alone does not reserve capacity.
2. Estimate the maximum session time as available compute credits divided
   by credits per hour. Leave time to start, install, validate and download.
   Set a budget alert or hard cap where available, an idle timeout and an
   independent timer. A running process can keep an idle timer from firing.
3. Benchmark the same fixed workload on each candidate machine, with
   identical precision, batch, decoding, seed and revisions. Include startup
   and checkpoint time when budgeting. Compare credits **per finished job**.
   A machine at 1.5 times the rate must finish in less than two thirds the
   time to save credits. A failed memory test disqualifies a machine.
4. Prefer on-demand compute for the first real run. Use interruptible
   capacity only if available and you can afford to lose the current epoch.
   On a free account check eligibility and any overage billing before
   starting a GPU. If blocked, the CPU activities below still work on an
   available CPU Studio or local machine.

Run this calculator in the terminal and replace both example quotes and
measured times. It assumes proportional billing. Check billing increments
and additional charges on your account.

```bash
python - <<'PY'
for machine, hourly, minutes in [('A', 1.0, 60), ('B', 1.5, 35)]:
    print(machine, round(hourly * minutes / 60, 3), 'compute credits per job')
PY
```

## 2. Create a CPU VM and identify persistent storage

1. Open **Studios** in your teamspace. Create a new private Studio from a
   Python or PyTorch environment. Select CPU in the machine selector and
   confirm the rate before starting. If opened from an existing Studio,
   check the current machine before starting it again.
2. Confirm who can access files, terminal history and logs. Avoid shared
   workspaces for sensitive data. Use the Studio editor's **Terminal →
   New Terminal** or terminal panel. Choose Bash. Keep credentials out
   of commands, Git URLs, saved notebooks and environment files.
3. In the file browser identify your Studio's persistent project folder.
   Run the checks below. A common path is
   `/teamspace/studios/this_studio`. Substitute the actual path. Never
   assume that a home folder, container filesystem, /tmp, VM-local disk or
   virtual environment survives a machine replacement.

```bash
pwd -P
whoami
nproc
free -h
df -h .
python --version
git --version
command -v nvidia-smi || echo "GPU tooling can be absent on CPU"
```

Set up a **new** folder. Copy the following block into a Bash terminal.
The private folder must be outside every Git working tree. File permissions
supplement provider access controls. They cannot isolate team members who
share the same operating-system identity.

```bash
umask 077
export STUDIO=/teamspace/studios/this_studio
cd "$STUDIO" || exit 1
export LAB="$STUDIO/bhaashik-lab"
export PRIVATE="$LAB/private"
export REPO="$LAB/BhaashikMTFinetuning"
mkdir -p "$PRIVATE"/{inputs,runs,cache,logs,lessons,envs}
if git -C "$PRIVATE" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  echo "Choose a persistent LAB outside Git before proceeding"
  exit 1
fi
date -u > "$PRIVATE/persistence-check.txt"
df -h "$PRIVATE"
```

**Before real work**, put the empty CPU Studio to sleep or stop it as in
section 8. Start the same Studio again, reset the four exported variables,
then read `cat "$PRIVATE/persistence-check.txt"`. Verify the same file
after switching to GPU. If missing, stop and locate persistent storage.
Keep a second independent, authorized backup even when this check passes.

## 3. Install from the refactor branch

Choose **one** installation source. For the accompanying download, upload
Bhaashik-Lightning-Training.zip to the LAB directory. Use a fresh LAB
if REPO already exists. Keep the ZIP and its checksum for recovery.

```bash
cd "$LAB"
test ! -e "$REPO" && python3 -m zipfile -e Bhaashik-Lightning-Training.zip "$LAB"
sha256sum Bhaashik-Lightning-Training.zip > "$PRIVATE/source.sha256"
cd "$REPO"
ls scripts/training_toy.py notebooks/Toy0*.ipynb
```

Alternatively, clone once from the lab directory. If using a private fork, use the
Studio's supported GitHub authorization. Use the clone for the latest branch changes. The training ZIP is a snapshot for offline practice. Keep each version in a separate folder. Git commands below apply only to a clone.

```bash
cd "$LAB"
git clone --branch refactor/parallel-data --single-branch \
  https://github.com/bhaashik/BhaashikMTFinetuning.git "$REPO"
cd "$REPO"
git branch --show-current
git rev-parse HEAD | tee "$PRIVATE/code-revision.txt"
git status --short
ls scripts/training_toy.py notebooks/Toy0*.ipynb
```

Use a fresh Python 3.11 or 3.12 virtual environment. The examples use 3.12.
If missing, select a suitable Python image or substitute python3.11.
Keep separate CPU and GPU environments to avoid replacing CUDA wheels.
Do not upgrade packages mid-run.

```bash
cd "$REPO"
python3.12 -m venv "$PRIVATE/envs/cpu"
source "$PRIVATE/envs/cpu/bin/activate"
export HF_HOME="$PRIVATE/cache/huggingface"
export MPLCONFIGDIR="$PRIVATE/cache/matplotlib"
export PYTHONNOUSERSITE=1
python -m pip install --upgrade pip
python -m pip install -e '.[publication]'
python -m pip check
bhaashik --help
python scripts/ui/launch.py --list
```

This light installation is enough to score existing outputs and generate
reports. For CPU training lessons add the following. PyTorch 2.6.0 CPU,
Transformers 4.46.3, NumPy 1.26.4 and PyArrow 18.1.0 form the tested CPU
combination. Use only trusted model and Trainer files.

```bash
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[train,publication]' numpy==1.26.4 pyarrow==18.1.0
python -m pip check
python -m pip freeze > "$PRIVATE/cpu-packages.txt"
python -c "import torch,sys; print(sys.executable, torch.__version__, torch.cuda.is_available())"
```

Expect False on CPU. To use the notebooks in the Studio editor, also run
`python -m pip install ipykernel` and
`python -m ipykernel install --user --name bmm-cpu --display-name "BMM CPU"`.
Select that kernel. No local web server is necessary.

## 4. Rehearse training and recovery on CPU

From REPO with the CPU environment active, use these self-contained
lessons. They create new folders, audit invented splits, initialize a tiny
model and do real gradient updates. No model download or private file is
needed. Toy03 trains all weights. Toy04 first trains a tiny model on separate
phrases, then adapts low-rank attention weights on phrases.

```bash
python scripts/training_toy.py --help
python scripts/training_toy.py full --root "$PRIVATE/lessons" --pause
```

Copy the exact printed path. Inspect it and paste it when prompted below.
Try this after stopping and restarting the CPU Studio for a real recovery
drill. Follow section 9 first if opening a fresh terminal.

```bash
read -r -p "Printed toy-full folder: " TOY
ls -lh "$TOY/adapted/checkpoints/checkpoint-6"
python scripts/training_toy.py full --resume "$TOY"
python scripts/training_toy.py lora --root "$PRIVATE/lessons"
```

The first lesson stops at optimizer step 6 and resumes toward step 72.
Without --pause the same demonstration continues automatically. Expect
development losses, updated parameter counts, translations, BLEU and
chrF++ plus metrics.json. Short examples can yield zero BLEU. The two
test pairs cannot establish quality. Compare only the baseline and
candidate within a lesson. For interactive practice use
`notebooks/Toy03-Training.ipynb` or `notebooks/Toy04-LoRA.ipynb`.

For an example dashboard, paste the printed evaluation directory containing
the two JSONL files. Use a fresh output path on each attempt.

```bash
read -r -p "Evaluation folder: " EVAL
python scripts/ui/launch.py dashboard "$EVAL/candidate.jsonl" "$EVAL/dashboard" \
  --baseline "$EVAL/baseline.jsonl" --samples 20 --seed 42
python scripts/ui/launch.py publication "$EVAL/dashboard/analysis.json" "$EVAL/notes" --toy
```

Open index.html locally after downloading the dashboard. Keep the four
files under notes together. For real saved analyses, omit --toy and use
the [publication instructions](publication.md). CPU also handles data
checks, source-copy controls, offline review and agreement. The official
Phase 5.6 notebook requires CUDA even when some later calculations use CPU.

## 5. Switch to a GPU VM

1. Finish or checkpoint the CPU job first. Save all files. Changing the
   machine can restart the environment. In the Studio machine selector
   choose a single NVIDIA GPU, verify the rate and confirm the switch.
   Wait for the Studio to reconnect. If direct switching is unavailable,
   stop first and select the new machine before restarting. If you must
   create another Studio, restore your verified files there first.
2. Open a new terminal. Restore the paths from section 9, check your test
   file and run `nvidia-smi`. Confirm GPU name, driver, free video memory
   and other workloads. A missing driver needs a working GPU image.
   Do not install a system driver in the Studio.
3. Create the GPU environment once. This example uses the PyTorch 2.6
   CUDA 12.4 wheel **only when the driver and GPU support it**. Otherwise
   use the appropriate [official PyTorch installer](https://pytorch.org/get-started/locally/)
   and retest the toy lesson. The CUDA version printed by nvidia-smi
   indicates driver capability. The wheel carries its own runtime.

```bash
cd "$REPO"
python3.12 -m venv "$PRIVATE/envs/gpu"
source "$PRIVATE/envs/gpu/bin/activate"
export HF_HOME="$PRIVATE/cache/huggingface" MPLCONFIGDIR="$PRIVATE/cache/matplotlib"
export PYTHONNOUSERSITE=1
python -m pip install --upgrade pip
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -e '.[train,publication]' numpy==1.26.4 pyarrow==18.1.0
python -m pip check
python -m pip freeze > "$PRIVATE/gpu-packages.txt"
python - <<'PY'
import sys, torch
print(sys.executable, torch.__version__, torch.version.cuda)
assert torch.cuda.is_available(), "Check machine, kernel, wheel and driver"
print(torch.cuda.get_device_name(0), torch.cuda.mem_get_info())
print(torch.ones(2, device="cuda").sum().item())
PY
python scripts/training_toy.py lora --gpu --root "$PRIVATE/lessons"
```

The arithmetic check should print 2.0. Watch `watch -n 5 nvidia-smi` in a
second terminal. Stop the monitor with Ctrl+C. For an inference-only R1
trial, follow the [separate notebook setup](phase56-colab-kaggle.md).
Do not use the training config below on R1. The toy GPU exercise is a
software smoke test, not a memory estimate for the 600M checkpoint.

## 6. Run a real training job from Bash

This section is for **separately approved data**. Skip it for the toy
lessons or the R1 inference experiment. Use a single GPU. The example is
Bhojpuri to Hindi NLLB LoRA with batch 1, gradient accumulation 16, four
epochs and a maximum length of 128. These are starting settings.
Inspect truncation, validation loss, time and memory on a separate pilot.
A small pilot must have enough optimizer updates to reach a save boundary.

1. Put your reviewed train.jsonl, dev.jsonl and test.jsonl in
   `$PRIVATE/inputs`. Use UTF-8 and the [data schema](data.md).
   The split audit checks IDs, text and documents. It cannot verify
   licensing or historical contamination. Never tune on the test set.
2. Review the [model terms](https://huggingface.co/facebook/nllb-200-distilled-600M).
   Copy the full 40-character commit ID from the model history. For gated
   resources use an approved credential store with a read-only token.
   Never put credentials into the config or a shell command.
3. Create a unique job folder. Keep that folder path for every restart.
   The following assumes you have already activated the GPU environment.

```bash
cd "$REPO"
set -euo pipefail
export JOB="$PRIVATE/runs/bho-hin-s42-01"
mkdir "$JOB" || exit 1
bhaashik audit --train "$PRIVATE/inputs/train.jsonl" \
  --dev "$PRIVATE/inputs/dev.jsonl" --test "$PRIVATE/inputs/test.jsonl" \
  > "$JOB/audit.json" || exit 1
read -r -p "NLLB revision: " REV
export REV
python - <<'PY'
import json, os, re
from pathlib import Path
job, inputs = Path(os.environ['JOB']), Path(os.environ['PRIVATE'])/'inputs'
config = json.loads(Path('configs/nllb-bho-hin.json').read_text())
revision = os.environ['REV']
if not re.fullmatch('[a-f0-9]{40}', revision):
    raise ValueError('Use the complete immutable model commit ID')
audit = json.loads((job/'audit.json').read_text())
config.update(revision=revision, train_file=str(inputs/'train.jsonl'),
              dev_file=str(inputs/'dev.jsonl'), output_dir=str(job/'model'),
              split_sha256=audit['sha256'], group_by_document=True,
              mode='lora', epochs=4, batch_size=1, gradient_accumulation_steps=16,
              checkpoint_storage='working', checkpoint_model_only=False,
              checkpoint_limit=2, checkpoint_cleanup_on_success=False)
with (job/'train.json').open('x') as f:
    json.dump(config, f, indent=2)
print('Full Trainer states will be under', job/'model/checkpoints')
PY
df -h "$JOB" "$PRIVATE/cache"
python -m pip freeze > "$JOB/packages.txt"
python -c 'import torch; assert torch.cuda.is_available(), "Select GPU first"' || exit 1
bhaashik train --config "$JOB/train.json" 2>&1 | tee "$JOB/train.log"
```

For a long run start a terminal multiplexer **before** the training command,
if provided. For example, launch `tmux new -s bmm` after exporting JOB,
reactivate the environment and run `set -o pipefail` inside the new shell.
Detach with Ctrl+B then D. Reattach with `tmux attach -t bmm`. A detached
job continues using credits. tmux handles a dropped connection only while
the machine and process remain alive. It cannot keep a job running through
a VM stop. In another terminal use `tail -f "$JOB/train.log"`,
`du -sh "$JOB/model/checkpoints"` and `df -h "$JOB"`.
Avoid launching a duplicate after a browser reconnect.

The trainer checks free disk space, with a default 5 GiB floor. That floor
is not a size estimate. Allow for both retained checkpoints, a new save
before rotation, optimizer state, the full merged export and any backups.
Use a distinct authorized backup location. For automatic copies before
training, see [checkpoint storage](checkpoint-storage.md), especially
`checkpoint_backup = "mounted_directory"` and `checkpoint_backup_directory`.
Verify the mount is real and not just a local folder. Keep backup names
unique because the backup path uses the output folder's basename plus
checkpoint number. Use a separate backup root per job.

## 7. Understand which files can resume

| What survived | Safe next action |
|---|---|
| Browser closed, machine still running | Reconnect, inspect tmux, processes and log. Do not restart a live job. |
| Full Trainer checkpoint from the same job | Restore the original files and paths. Use section 9. |
| Only model weights or a merged model | Evaluate or start a new explicitly labeled warm start from a compatible complete model. The previous optimizer, scheduler and RNG cannot be inferred. |
| Only a LoRA adapter | Preserve the original base and adapter. An adapter alone is not a full NLLB model or a complete training state. |
| Phase 5.6 trial ZIP | Reuse verified completed systems. A partially generated system needs another inference run. No optimizer state exists. |
| Step 10 analysis.json or step 12 summary ZIP | Use the CPU reporting workflow for intact analysis JSON. The summary ZIP alone cannot regenerate predictions. |

**Configure before the first epoch.** The project defaults to automatic
scratch storage and model-only saves. Use `checkpoint_storage="working"`
and `checkpoint_model_only=false` in JSON as in section 6. The trainer
saves at **epoch boundaries**. An interruption before the first save can
lose the entire first epoch. Between saves, work since the previous
complete checkpoint may have to be repeated. There is no automatic
mid-batch VM recovery. Checkpoint numbers count optimizer updates.
The best validation checkpoint can differ from the latest resumable one.

## 8. Sleep, stop, switch machines and protect your work

1. Save editor buffers and notebooks. Record the teamspace, Studio name,
   absolute LAB and JOB paths, build revision, machine, package list and
   latest complete checkpoint. Wait for the epoch save and backup to
   finish. Check that trainer_state.json, optimizer.pt, scheduler.pt,
   rng_state.pth and model or adapter files are present. Avoid copying
   a checkpoint while it is changing.
2. If you must interrupt, wait for a complete checkpoint then use Ctrl+C
   in the training terminal. Confirm the process exited. This does not
   request an extra checkpoint. Check logs, file sizes and timestamps.
   For a finished job verify run_manifest.json and tokenizer/model files.
3. While the job is idle, archive the whole job including the best and
   latest checkpoints. Preserve inputs, environment pins and original
   base revision separately in approved storage. The archive may contain
   private text and model files. Never add it to Git or a public bucket.

```bash
cd "$PRIVATE/runs"
du -sh "$JOB"
df -h "$PRIVATE"
NAME=$(basename "$JOB")
ARCHIVE="$PRIVATE/$NAME-$(date -u +%Y%m%dT%H%M%SZ).tar.gz"
tar -czf "$ARCHIVE" -C "$PRIVATE/runs" "$NAME" &&
  tar -tzf "$ARCHIVE" >/dev/null &&
  sha256sum "$ARCHIVE" | tee "$ARCHIVE.sha256"
```

4. Download the archive and digest via the private file browser or copy
   to independent approved storage. Verify the digest at the destination.
   If disk is tight, back up to an existing authorized mount directly.
   Keeping two files on the same machine is not disaster recovery.
5. Open the Studio machine or power menu. Choose **Sleep**, **Stop** or
   the equivalent offered by your account. Read the confirmation for
   running processes and retained files. Treat memory, shell variables,
   open terminals and temporary disks as disposable even if session
   restoration is offered. Do not delete the Studio. Do not rely on
   closing the browser, disconnecting SSH or using Linux shutdown.
6. Return to the Studios list. Confirm the machine is sleeping or stopped,
   check running jobs and other allocations separately and verify usage
   in billing. Storage or other resources can remain chargeable. If
   switching to CPU, verify that the GPU allocation ended. Stop the CPU
   too when finished. A low CPU rate need not mean zero cost.

## 9. Wake and resume from the terminal

Open the **same** Studio. Select the previously used machine type if
available and choose Start, Wake or Resume. Check the quote first. When
connected, open a new terminal. Restore paths every time, using the
original values. Confirm an existing process is not still running.

```bash
umask 077
export STUDIO=/teamspace/studios/this_studio
export LAB="$STUDIO/bhaashik-lab"
export PRIVATE="$LAB/private"
export REPO="$LAB/BhaashikMTFinetuning"
export HF_HOME="$PRIVATE/cache/huggingface"
export MPLCONFIGDIR="$PRIVATE/cache/matplotlib"
export PYTHONNOUSERSITE=1
export JOB="$PRIVATE/runs/bho-hin-s42-01"
cat "$PRIVATE/persistence-check.txt"
cd "$REPO" || exit 1
source "$PRIVATE/envs/gpu/bin/activate"  # substitute "$PRIVATE/envs/cpu/bin/activate" on CPU
python -m pip check
ps -u "$USER" -o pid,etime,cmd | grep '[b]haashik train' || true
nvidia-smi  # GPU machine only
```

If the environment vanished or Python changed, repeat the matching
environment installation with the saved versions. Check the original
code revision with `git rev-parse HEAD` if using Git. If the job is
missing, verify a trusted backup with `sha256sum` against the saved
digest. Extract it only to a clean location and restore its original
absolute paths. Never overwrite a live or partially recovered job.
For a toy lesson use section 4's --resume command instead of the following
production example.

### Select a complete checkpoint

The following check targets section 6's single-GPU, unsharded NLLB LoRA
recipe. Run it only on your own trusted files. It checks presence and
metadata, not authenticity. Use the newest **complete** step in numerical
order. If the newest save is partial, recover the last known good backup
into a clean job tree before resuming. Avoid editing the checkpoint.

```bash
ls -dv "$JOB"/model/checkpoints/checkpoint-*
read -r -p "Complete checkpoint number, digits only: " STEP
export STEP
python - <<'PY'
import json, os
from pathlib import Path
from bhaashik.data import file_hash
job = Path(os.environ['JOB']).resolve()
cfg = json.loads((job/'train.json').read_text())
out = job/'model'
step = int(os.environ['STEP'])
ck = out/'checkpoints'/f'checkpoint-{step}'
if (out/'run_manifest.json').exists():
    raise ValueError('Completed export found. Evaluate instead of resuming.')
if cfg['checkpoint_model_only'] or cfg['output_dir'] != str(out):
    raise ValueError('Restore the original full-state run and absolute path')
required = ['trainer_state.json','optimizer.pt','scheduler.pt','rng_state.pth',
            'adapter_config.json','adapter_model.safetensors']
for name in required:
    p = ck/name
    if not p.is_file() or p.stat().st_size == 0:
        raise ValueError(f'Missing or empty file {p}')
state = json.loads((ck/'trainer_state.json').read_text())
if state['global_step'] != step or step >= state['max_steps']:
    raise ValueError('Wrong step or end of training. Inspect the job before proceeding.')
best = state.get('best_model_checkpoint')
if best and not (Path(best)/'adapter_model.safetensors').is_file():
    raise ValueError('Also restore the best checkpoint used for final selection')
for split in ['train','dev']:
    if file_hash(cfg[split+'_file']) != cfg['split_sha256'][split]:
        raise ValueError('Restore original '+split+' data')
cfg['resume_from_checkpoint'] = str(ck)
with (job/f'resume-{step}.json').open('x') as f:
    json.dump(cfg, f, indent=2)
print('Resume from', step, 'toward', state['max_steps'])
PY
```

Only after successful checks, verify the GPU again and resume. Keep
the base revision, split hashes, optimizer, total epochs, seed, batch,
accumulation, precision and device configuration unchanged. Do not
subtract completed epochs. Retain the original train.json. For a second
attempt inspect any existing resume config before reusing it.

```bash
set -o pipefail
python -c 'import torch; assert torch.cuda.is_available()' || exit 1
bhaashik train --config "$JOB/resume-$STEP.json" 2>&1 | tee -a "$JOB/resume-$STEP.log"
```

Confirm global steps advance from the saved point. Look for missing
state warnings or an unexpected start at zero. Exact continuation requires
matching software and state. Different hardware or nondeterministic GPU
operations can still change the numbers. For a full model, check
model.safetensors or every indexed shard instead of the adapter files.
Never disable restricted checkpoint loading globally to fix an error.

## 10. Generate predictions and move evaluation to CPU

First inspect trainer_history.json and run_manifest.json. Select settings
on development data. For the example below set SPLIT to dev. Use test only
once the experiment is locked. Generate both systems on the same GPU with
the same settings. Use fresh directories so previous predictions survive.

```bash
set -euo pipefail
export SPLIT=dev
export EVAL="$JOB/eval-$SPLIT"
mkdir "$EVAL" || exit 1
python - <<'PY'
import os,json
from pathlib import Path
from bhaashik.data import file_hash
job = Path(os.environ['JOB'])
split = os.environ['SPLIT']
assert file_hash(Path(os.environ['PRIVATE'])/'inputs'/(split+'.jsonl')) == json.loads((job/'audit.json').read_text())['sha256'][split]
PY
REV=$(python -c 'import os,json; print(json.load(open(os.environ["JOB"]+"/train.json"))["revision"])')
settings=(--src bho_Deva --tgt hin_Deva --input "$PRIVATE/inputs/$SPLIT.jsonl" --batch-size 1 --max-length 128 --max-new-tokens 128 --beams 4)
bhaashik translate --model facebook/nllb-200-distilled-600M --revision "$REV" \
  "${settings[@]}" --output "$EVAL/baseline.jsonl"
bhaashik translate --model "$JOB/model" "${settings[@]}" --output "$EVAL/candidate.jsonl"
```

After verifying both prediction files and their manifests, follow the
shutdown checklist. Reconnect on CPU and repeat section 9's environment
block using the CPU environment. Reset SPLIT and EVAL as above. Do not
repeat mkdir or translation. Keep at least two independent documents per
route for paired bootstrap. Report very small samples as exploratory.

```bash
export SPLIT=dev
export EVAL="$JOB/eval-$SPLIT"
bhaashik evaluate --input "$EVAL/candidate.jsonl" --baseline "$EVAL/baseline.jsonl" \
  --output "$EVAL/evaluation.json" --samples 1000 --seed 42
python scripts/ui/launch.py dashboard "$EVAL/candidate.jsonl" "$EVAL/dashboard" \
  --baseline "$EVAL/baseline.jsonl" --samples 1000 --seed 42
python scripts/ui/launch.py publication "$EVAL/dashboard/analysis.json" "$EVAL/notes"
```

File-mode scoring cannot certify checkpoint provenance. Keep the training
config, comparison manifests and original revision with your results.
Inspect translations and [human review](analysis.md) before drawing
conclusions. Back up and stop the CPU machine too.

## Recovery checklist

| Symptom | Action |
|---|---|
| Machine unavailable | Use CPU to inspect files while waiting. Record any hardware change before resuming. |
| GPU visible only in terminal | Compare Python executables, select the right kernel and restart. Check the wheel and driver. |
| Out of memory | Stop other workloads you own. Try a smaller pilot or LoRA in a fresh job. A change of batch or precision changes the experiment. |
| No checkpoint yet | The first epoch may be incomplete. Check paths and storage settings. Resume requires a complete save. |
| Disk nearly full | Check both model cache and job volume, back up complete runs and choose a larger persistent volume before continuing. |
| Resume fails on NumPy RNG | Use the matching refactor code and pinned packages. Confirm a trusted complete checkpoint. Do not override PyTorch's loader protection. |
| Old job appears empty | Check the team, Studio, mount and absolute path first. Do not create a new job on top of missing data. |
| Still charged | Check each Studio, separate jobs, storage and other team resources. Save timestamps and contact Lightning support for billing discrepancies. |

See [general troubleshooting](troubleshooting.md) and the [notebook
quickstart](phase56-quickstart.md). Pricing, retention and button labels
must be verified against your team's current Studio interface.
