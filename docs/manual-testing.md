# Bhaashik manual merge checklist
Lightning AI Studio · CPU first, then one GPU · Three refactor candidates

Start with an empty checklist. Mark a step PASS only after checking its expected result. Use FAIL for wrong behavior, BLOCKED for unavailable resources and N/A only with a written reason. Keep one record per tested revision set. A previous local pass cannot certify a Lightning run. All examples use Bash. Run one block at a time and stop on unexpected errors. Do not paste secrets in commands, logs or notes.

| Candidate | Branch | Code baseline before checklist publication | What to decide |
|---|---|---|---|
| [PyAlign](https://github.com/bhaashik/BhaashikPyAlign/tree/refactor/reconcile-pyalign) | refactor/reconcile-pyalign | 2a4384a | Review, approvals, interchange and neural alignment |
| [EmbedAlign](https://github.com/bhaashik/BhaashikEmbedAlign/tree/refactor/corpus-alignment) | refactor/corpus-alignment | c48f3c6 | Proposal generation, traceability and embedding workflows |
| [MT](https://github.com/bhaashik/BhaashikMTFinetuning/tree/refactor/parallel-data) | refactor/parallel-data | ab9ae71 | Training, resume, evaluation, publication and Phase 5.6 |

**Testing order** · C01–C14 on CPU → G01–G06 on GPU → D01–D02 for merge review.

## 1. Lightning CPU workspace

### C01 · Create a private Studio
- [ ] In [Lightning](https://lightning.ai/) select your teamspace, check members, billing, credits, storage fees and idle controls. Create a private Studio on CPU. Start around 4 vCPU and 16 GB RAM if available. Check the actual quote before starting.
- [ ] Open Terminal. Choose a persistent, writable folder outside any checkout in the file browser. Open Bash there. Use the same folder after each restart. Record its absolute path privately.

```bash
pwd -P
df -h .
free -h
git --version
python3.12 --version
node --version
git rev-parse --is-inside-work-tree 2>/dev/null || echo "Outside Git"
```

Expect Python 3.12, Git, Node 24 and Outside Git. If inside Git, change folders. Use a Python 3.12 image and install Node 24 through an approved package manager if missing. With nvm already installed use `nvm install 24` and `nvm use 24`. Leave room for two environments and model caches. Recheck free space before downloading weights. Do not expose a public app or port.

### C02 · Create one isolated test run
- [ ] Run once. Save the printed LAB path. A new run gets a new directory.

```bash
umask 077
export LAB=$(mktemp -d "$PWD/bmm-check-XXXXXX")
echo "$LAB"
cd "$LAB"
mkdir private
cat > paths.sh <<'SH'
umask 077
set -o pipefail
export LAB="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
export PY="$LAB/BhaashikPyAlign" EMB="$LAB/BhaashikEmbedAlign"
export MT="$LAB/BhaashikMTFinetuning" OUT="$LAB/private"
export EMBEDALIGN_SRC="$EMB/src" MTFINETUNING_SRC="$MT/src"
export HF_HOME="$OUT/hf" MPLCONFIGDIR="$OUT/mpl" OMP_NUM_THREADS=1
export PYTHONNOUSERSITE=1
unset PYTHONPATH
SH
source "$LAB/paths.sh"
date -u > "$OUT/started.txt"
```

Expect paths.sh and private alongside the future clones. If mkdir fails, verify the mount and ownership. Do not proceed from a temporary folder. For any fresh terminal, paste the saved path when prompted.

```bash
read -r -p "Absolute LAB folder: " LAB
source "$LAB/paths.sh"
cat "$OUT/started.txt"
```

### C03 · Check out the three candidates
- [ ] Clone once. If a folder exists already, inspect it and use a new LAB for a new candidate. Do not pull over unfinished work.

```bash
cd "$LAB"
git clone --branch refactor/reconcile-pyalign https://github.com/bhaashik/BhaashikPyAlign.git "$PY"
git clone --branch refactor/corpus-alignment https://github.com/bhaashik/BhaashikEmbedAlign.git "$EMB"
git clone --branch refactor/parallel-data https://github.com/bhaashik/BhaashikMTFinetuning.git "$MT"
for r in "$PY" "$EMB" "$MT"; do
  echo "$r"
  git -C "$r" status -sb
  git -C "$r" rev-parse HEAD origin/main
done | tee "$OUT/revisions.txt"
```

- [ ] Verify the branch names. The table identifies the code before the checklist was added. Record the actual full hashes you cloned. Expect a later documentation commit. The two hashes per checkout are candidate and main. Expect no changed files. Review changes since each baseline with the commands below. If code changed, reassess the expected results before testing. If authentication fails use Studio's GitHub connection. Never paste credentials into a URL.

```bash
git -C "$PY" diff --stat 2a4384a HEAD
git -C "$EMB" diff --stat c48f3c6 HEAD
git -C "$MT" diff --stat ab9ae71 HEAD
```

### C04 · Install the CPU test environment
- [ ] Use the MT package and the two alignment source paths. This avoids mixing the two bhaashik namespaces during installation. The probe and exchange use explicit paths. Rehearse packaging separately in C05.

```bash
cd "$LAB"
python3.12 -m venv cpu
source "$LAB/cpu/bin/activate"
python -m pip install -U pip
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e "$MT[train,publication,dev,web]" -e "$EMB" sortedcontainers fasttext-wheel==0.9.2 lxml psutil ipykernel numpy==1.26.4 pyarrow==18.1.0
python -m pip check
python -m pip freeze > "$OUT/cpu-packages.txt"
python -c 'import torch,sys; print(sys.executable,torch.__version__,torch.cuda.is_available())'
python -m ipykernel install --user --name "cpu-$(basename "$LAB")" --display-name "CPU $(basename "$LAB")"
```

Expect the cpu interpreter, CPU Torch, False and no broken requirements. Keep freeze files private. On a wheel error verify Python version and Linux architecture. Use a supported x86-64 image if needed. If a managed kernel ignores activation, select the named kernel and print sys.executable again. Use separate environments for project-specific extensions.

### C05 · Check packaging and command discovery
- [ ] Install PyAlign separately. Smoke-test each entry point and the master launcher.

```bash
python3.12 -m venv "$LAB/review"
"$LAB/review/bin/python" -m pip install "$PY"
"$LAB/review/bin/bhaashik-parallel" --help
"$LAB/review/bin/bhaashik-review" --help
biembed-sentence-align --help
bhaashik --help
cd "$MT"
python scripts/ui/launch.py --list
python scripts/ui/launch.py publication --guide
python scripts/ui/launch.py
```

Check the list covers all three projects. Search for propose, dashboard and publication, inspect previews and quit without executing examples against private files. If a module is missing check `which python`, sibling directory names and the launcher overrides in [UI instructions](https://github.com/bhaashik/BhaashikMTFinetuning/blob/refactor/parallel-data/scripts/ui/README.md). An optional SSF warning means treebank refinement remains untested.

## 2. CPU review and interchange

### C06 · Prepare and align the bundled pilot
- [ ] Use only the public pilot. Keep all outputs in the private folder. Use a fresh folder for retries.

```bash
cd "$OUT"
PYTHONPATH="$PY/src:$EMB/src" python -m bhaashik.align.parallel prepare "$PY/examples/parallel/pilot.jsonl" input --kind jsonl --corpus pilot --segmentation indic --source-lang bho_Deva --target-lang hin_Deva
python -m bilingual_embeddings.corpus_repair.proposals input/proposals.jsonl dp.jsonl --method dp
PYTHONPATH="$PY/src:$EMB/src" python -m bhaashik.align.parallel start-review dp.jsonl project.json
wc -l dp.jsonl
python -c 'import json; p=json.load(open("project.json")); print(p["format"],len(p["rows"]))'
```

Expect five rows, format bhaashik.review/2, two duplicate flags and one unmatched case. Check row 2 has two target segments, row 3 carries a duplicate flag and row 5 lacks a target. Preserve segment IDs. If counts differ, check indic segmentation, DP method, the fixture and the original row order. Do not silently drop gaps or duplicates.

### C07 · Verify decisions survive reopening
- [ ] Start the editor in a second terminal after restoring LAB as in C02.

```bash
"$LAB/review/bin/bhaashik-review" --port 8765
```

Use an authenticated private tunnel to the Studio loopback service if your account provides one. A browser on your laptop cannot reach Studio loopback directly. If unavailable, download only the synthetic project.json, run the following on a local machine with Python 3.12, then open http://127.0.0.1:8765/ there. The pinned install below matches the PyAlign code baseline. Substitute your full tested SHA if the editor code has changed. Do not make a public port.

```bash
python3.12 -m venv review-local
review-local/bin/python -m pip install "git+https://github.com/bhaashik/BhaashikPyAlign.git@2a4384a92aa8601107b3412e20594627bf2302c9"
review-local/bin/bhaashik-review --port 8765
```

- [ ] Open project.json, use a test reviewer and keep the original order. Inspect the text edit preview and cancel. In Verification approve Translation alone for row 1 and check MT eligibility still requires Sentence alignment. Add a note, click out, undo and redo. Save and reopen. Check decisions and history.
- [ ] Set **both** Translation and Sentence alignment on rows 1–4 to Approved, Rejected, Flagged, Approved respectively. Leave row 5 pending. Save as checked.json. Reopen, compare all five decisions and transfer checked.json to OUT. Stop the editor with Ctrl+C. If the port is busy use 8877 on both ends. See [editor modes](https://github.com/bhaashik/BhaashikPyAlign/blob/refactor/reconcile-pyalign/docs/REVIEW.md).

### C08 · Export and challenge the approval filter
- [ ] In the original CPU terminal finalize and import. Use Node 24.

```bash
cd "$OUT"
PYTHONPATH="$PY/src:$EMB/src" python -m bhaashik.align.parallel finalize checked.json release
cat release/counts.json
python -m bhaashik.review_import release --output pilot-train.jsonl
wc -l release/approved.jsonl pilot-train.jsonl
```

Expect two approved rows in each file. Verify rejected, flagged and unmatched text is absent from the import. If wrong, inspect both approval tabs and saved file, then retry with fresh destinations. Never edit the release to make counts match.

- [ ] Run this negative test on a disposable copy only.

```bash
cp -r release corrupt-copy
printf '\n' >> corrupt-copy/approved.jsonl
python -m bhaashik.review_import corrupt-copy --output must-not-exist.jsonl
echo "Expected nonzero, observed $?"
test ! -e must-not-exist.jsonl && echo "No unsafe export"
```

Expect an integrity error and no output. A missing dependency or wrong path is not a successful rejection. If modified content passes, block the interchange changes across all three repositories.

### C09 · Run regressions with sibling paths
- [ ] Record failures and skips separately. Run from the CPU environment. Keep these logs private.

```bash
cd "$PY"
PYTHONPATH="src:$EMBEDALIGN_SRC" python -m pytest -q -rs | tee "$OUT/py.log"
node --test tests/*.test.mjs | tee "$OUT/node.log"
cd "$EMB"
PYTHONPATH="src:$PY/src" python -m pytest -o addopts='' -q -rs | tee "$OUT/embed.log"
cd "$MT"
PYTHONPATH=src python -m pytest -q -rs | tee "$OUT/mt.log"
```

Reference counts at the listed revisions are 126 PyAlign Python, 21 Node, 454 EmbedAlign with 24 conditional skips, and 209 MT including five branch checks. Verify zero failures and inspect every skip. The EmbedAlign override disables optional coverage flags. If exchange skips, check node, EMBEDALIGN_SRC and MTFINETUNING_SRC. If MT sees the wrong package, unset global PYTHONPATH and rerun from MT. Warnings about deprecated Trainer arguments are distinct from test errors.
## 3. CPU training, recovery and reports

### C10 · Test the alignment libraries on CPU
- [ ] Create a reusable device probe. It builds random weights locally. It checks computation and index ranges, not alignment quality.

```bash
cd "$OUT"
cat > probe.py <<'PY'
import math, sys, tempfile, torch
from pathlib import Path
from bilingual_embeddings.pretrain.losses import LexicalAnchorPair, lexical_anchor_loss
from bhaashik.align.backends.transformers import TransformersAlignWrapper
from transformers import BertConfig, BertModel, BertTokenizerFast
d = sys.argv[1]
torch.manual_seed(42)
x = torch.eye(2, device=d, requires_grad=True)
loss = lexical_anchor_loss(x, [LexicalAnchorPair(0, 1, 1., "a", "b")])
loss.backward()
assert loss.device.type == d and abs(loss.item()-1) < 1e-5
assert torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0
print("EmbedAlign", d, loss.item())
with tempfile.TemporaryDirectory() as tmp:
    vocab = Path(tmp)/"vocab.txt"
    vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nred\nblue\n")
    BertTokenizerFast(vocab_file=str(vocab)).save_pretrained(tmp)
    BertModel(BertConfig(vocab_size=7, hidden_size=16, num_attention_heads=2,
              intermediate_size=32, num_hidden_layers=2)).save_pretrained(tmp)
    a = TransformersAlignWrapper(tmp, align_layer=1, device=d)
    links = a.align_sentences_raw("red blue", "blue red")
    assert next(a.model.parameters()).device.type == d
    assert links and all(0 <= i < 2 and 0 <= j < 2 and math.isfinite(p)
                         for i,j,p in links)
    print("PyAlign", d, links)
PY
PYTHONPATH="$PY/src:$EMB/src" python "$OUT/probe.py" cpu
```

Expect EmbedAlign cpu 1.0 and nonempty PyAlign cpu links. An attention fallback warning can occur with Transformers 4.46.3. If import fails, verify the source paths and package versions. A zero gradient, invalid index or nonfinite score fails the respective backend.

### C11 · Run the beginner notebooks
- [ ] Copy the clean notebooks outside Git. Start each with a fresh CPU kernel. Use a separate working folder for every run. Keep installation disabled if the environment already meets the lesson requirements.

```bash
mkdir "$OUT/lessons"
cp "$MT"/notebooks/Toy0[1-4]*.ipynb "$OUT/lessons/"
ls "$OUT/lessons/"
```

| Notebook | Manual observation | Stop and investigate |
|---|---|---|
| Toy01 | Four examples, exact match rises from 50% to 75% | Stale variables or edited examples |
| Toy02 | Three exact matches, inspect number issue and reviewer disagreement, generate toy publication ZIP | Missing plots, dashboard or reviewer export |
| Toy03 | All model weights train, pause at 6, resume through 72, inspect development loss and two test hypotheses | Missing optimizer state or evaluation rows |
| Toy04 | Base phase then fewer trainable parameters during LoRA, evaluate baseline and adapted model | Adapter count equals total or no baseline |

If a kernel restarts, reselect the correct environment. For Toy03/04 use the notebook restore instructions with the whole original folder. Weak output and even zero BLEU can be normal with two examples. Repeated or empty translations must remain represented.

### C12 · Pause full training and actually stop the CPU machine
- [ ] Use a clean terminal run separate from the notebook examples.

```bash
cd "$MT"
mkdir "$OUT/cpu-runs"
python scripts/training_toy.py full --root "$OUT/cpu-runs" --pause
read -r -p "Paste the printed toy-full directory: " RUN
printf '%s\n' "$RUN" > "$OUT/full.path"
C="$RUN/adapted/checkpoints/checkpoint-6"
ls -lh "$C"
(cd "$C" && sha256sum optimizer.pt scheduler.pt rng_state.pth trainer_state.json > "$OUT/state.sha256")
cat "$OUT/state.sha256"
sync
```

Expect Paused, four hashes and model files. Never stop during a write. Save the entire trusted lesson directory and original package list in approved private storage. If a state file is absent, check for a full checkpoint rather than a merged model. Do not load untrusted checkpoints.

- [ ] Close kernels. Use Studio's machine control to stop or sleep the CPU machine. Confirm its state and billing. Closing a tab or detaching tmux is insufficient. Wake the **same** Studio on CPU. Restore paths with C02's fresh-terminal block. Do not repeat the clone or create a new LAB.

### C13 · Verify recovery and evaluation
- [ ] Resume only if all hashes match and the original interpreter, code and mount are intact.

```bash
source "$LAB/cpu/bin/activate"
cd "$MT"
RUN=$(cat "$OUT/full.path")
(cd "$RUN/adapted/checkpoints/checkpoint-6" && sha256sum -c "$OUT/state.sha256")
```

Expect four OK lines. If missing, inspect the Studio identity, mount and backups. Never create empty replacement files. If an environment disappeared, reconstruct it with the original versions first.

```bash
python scripts/training_toy.py full --resume "$RUN" | tee "$OUT/resume.log"
python scripts/training_toy.py lora --root "$OUT/cpu-runs" | tee "$OUT/lora.log"
cat > "$OUT/verify.py" <<'PY'
import json, sys
from pathlib import Path
for arg in sys.argv[1:]:
    r = Path(arg)
    read = lambda path: json.loads(path.read_text())
    m = read(r/"adapted/run_manifest.json")
    s = read(r/"adapted/checkpoints/checkpoint-72/trainer_state.json")
    assert s["global_step"] == 72
    assert m["data"]["counts"] == {"train":12,"dev":2}
    assert str(m["config"]["resume_from_checkpoint"]).endswith("checkpoint-6")
    assert (m["trainable_parameters"] < m["total_parameters"]) == r.name.startswith("toy-lora-")
    for e in r.glob("evaluation-*"):
        scores = read(e/"metrics.json")
        assert scores["n"] == scores["paired_bootstrap"]["units"] == 2
        assert scores["paired_bootstrap"]["unit"] == "document"
        print(r.name, m["device"], s["global_step"], e)
    assert list(r.glob("evaluation-*/metrics.json"))
PY
python "$OUT/verify.py" "$OUT"/cpu-runs/toy-*
```

Expect two CPU lines and step 72. Look for resuming step 6 in each log. A new run from zero fails recovery. If training stopped early, preserve logs and inspect free space, optimizer state and versions. Never disable safe checkpoint loading. Use a fresh destination after a failed run.

### C14 · Inspect the dashboard and publication files
- [ ] Use the full-training evaluation directory printed above. Open the resulting HTML locally in a trusted browser.

```bash
cd "$MT"
read -r -p "Paste the full evaluation directory: " EVAL
python scripts/ui/launch.py dashboard "$EVAL/candidate.jsonl" "$OUT/dashboard" --baseline "$EVAL/baseline.jsonl" --samples 20 --seed 42
python scripts/ui/launch.py publication "$OUT/dashboard/analysis.json" "$OUT/notes" --toy
ls "$OUT/dashboard" "$OUT/notes"
```

Check both rows, filter and clear, inspect edits, record a rating and export reviewer JSON. Compare BLEU, chrF++ and TER with the tables in summary.md and summary.tex. Check scores.png and signals.png render, captions are legible and the example is labeled toy. If available, compile with a local TeX installation twice from the notes directory. Do not upload private reports to an online compiler. If plots are missing verify publication extras and a writable MPLCONFIGDIR. Never reuse a dashboard from another run.

## 4. Lightning GPU checks

### G01 · Approve cost and change machine
- [ ] Resolve CPU blockers for the component first. Note starting credits and time. Compare actual hourly rates. A T4 16 GB can be a low-cost inference pilot. Try one L4 24 GB first for LoRA when competitive. Compare credits per finished job using billed hours × rate. Neither capacity nor live pricing is guaranteed.
- [ ] Save work, verify backups, stop CPU kernels, select a single NVIDIA GPU in the same Studio and wait for Ready. Set an independent stop timer. Restore LAB using C02. Run these checks before installing anything.

```bash
nvidia-smi
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
cat "$OUT/started.txt"
df -h "$LAB"
```

If no GPU is listed, check allocation, quota and machine state. Do not pay for an idle session while diagnosing an unavailable accelerator. If storage changed, stop and recover the original mount.

### G02 · Install and verify CUDA
- [ ] Use a fresh GPU environment once. The example assumes a compatible Linux driver and GPU for PyTorch 2.6 CUDA 12.4. Confirm with [PyTorch's wheel matrix](https://pytorch.org/get-started/previous-versions/). The CUDA number in nvidia-smi describes driver capability. If incompatible, choose a supported image or wheel and record the deviation.

```bash
cd "$LAB"
python3.12 -m venv gpu
source "$LAB/gpu/bin/activate"
python -m pip install -U pip
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -e "$MT[train,publication]" -e "$EMB" sortedcontainers ipykernel numpy==1.26.4 pyarrow==18.1.0
python -m pip check
python -m pip freeze > "$OUT/gpu-packages.txt"
python -m ipykernel install --user --name "gpu-$(basename "$LAB")" --display-name "GPU $(basename "$LAB")"
python - <<'PY'
import torch, sys
print(sys.executable, torch.__version__, torch.version.cuda)
assert torch.cuda.is_available() and torch.cuda.device_count()==1
print(torch.cuda.get_device_name(0),torch.ones(4,device="cuda").sum().item())
PY
```

Expect GPU interpreter, CUDA build, selected GPU and 4.0. On False check `python -m pip show torch`, driver and selected environment. Restart any kernel that previously hid CUDA. Never accept CPU fallback for a GPU check.

### G03 · Run both alignment backends on CUDA
- [ ] In another terminal observe memory and utilization with `nvidia-smi -l 2` and stop monitoring with Ctrl+C. In the original terminal run the identical C10 probe.

```bash
PYTHONPATH="$PY/src:$EMB/src" python "$OUT/probe.py" cuda | tee "$OUT/alignment-gpu.log"
```

Expect EmbedAlign cuda 1.0 and bounded PyAlign cuda links. Small rounding differences are acceptable. This verifies device placement, gradient computation and a model forward pass. If proposing pretrained alignment or large-scale embedding training for merge, separately run the intended model on an approved held-out fixture and record model revision, accuracy, peak memory and throughput. Do not extend this probe's pass to those features.

### G04 · Pause GPU LoRA and resume after a real machine stop
- [ ] Use a fresh run. Save the original GPU name and exact checkpoint before sleeping.

```bash
cd "$MT"
mkdir "$OUT/gpu-runs"
python scripts/training_toy.py lora --gpu --root "$OUT/gpu-runs" --pause
read -r -p "Paste the GPU toy-lora folder: " GPU_RUN
printf '%s\n' "$GPU_RUN" > "$OUT/gpu.path"
(cd "$GPU_RUN/adapted/checkpoints/checkpoint-6" && sha256sum optimizer.pt scheduler.pt rng_state.pth trainer_state.json > "$OUT/gpu-state.sha256")
cat "$OUT/gpu-state.sha256"
sync
```

- [ ] Confirm four hashes. Back up the whole folder privately. Stop the GPU using Studio controls, verify compute has stopped, then wake the same Studio on the same GPU type. Restore LAB via C02 and check versions before resuming.

```bash
source "$LAB/gpu/bin/activate"
nvidia-smi
GPU_RUN=$(cat "$OUT/gpu.path")
(cd "$GPU_RUN/adapted/checkpoints/checkpoint-6" && sha256sum -c "$OUT/gpu-state.sha256")
```

- [ ] After four OK lines, run the following. Record elapsed time, cost and device from each manifest.

```bash
cd "$MT"
python scripts/training_toy.py lora --gpu --resume "$GPU_RUN"
python scripts/training_toy.py full --gpu --root "$OUT/gpu-runs"
python "$OUT/verify.py" "$OUT"/gpu-runs/toy-*
```

Expect the NVIDIA model name on both lines, step 72, two test documents and no NaN loss. Never resume a CPU lesson as a GPU lesson. If memory fails, close other kernels, inspect nvidia-smi and start a new pilot for any changed configuration. Keep the first failure. For notebook parity run Toy03 and Toy04 on separate fresh GPU kernels, setting USE_GPU to True before imports. Check that the same device and counts appear.

### G05 · Optional restricted Phase 5.6 R1 inference
- [ ] Required only for a claim that the real experiment works. Without corpus authorization, model access, budget or license clearance mark this BLOCKED and proceed to G06. Never use R1 for training or tuning. Use the [host protocol](https://github.com/bhaashik/BhaashikMTFinetuning/blob/refactor/parallel-data/docs/phase56-colab-kaggle.md) and [R1 safeguards](https://github.com/bhaashik/BhaashikMTFinetuning/blob/refactor/parallel-data/docs/phase56-r1.md).

```bash
mkdir "$OUT/r1"
cp "$MT/notebooks/Phase56-R1.ipynb" "$OUT/r1/"
```

1. Upload only the verified bmm-dev-r1.zip to this private directory. Keep raw sources and review queues off the host. Compare its SHA-256 with the authorized manifest. Use a separate, disposable GPU notebook kernel for the notebook installer. Avoid Run All.
2. Run step 1, restart, then set HOST to lightning and WORK_DIR to the absolute r1 directory. In step 2 check CUDA, host, batch and trial ID. Reuse both pinned revisions for repeat trials. Leave both empty only for an initial reference.
3. Steps 3–4 should report Runner ready and route counts 228, 285 and 54, totaling 567. A mismatch blocks the run. Never modify the manifest, reduce the cohort or bypass guards.
4. Step 5 uses the hidden read-token prompt. Save both model revisions privately. Step 6 runs NLLB. Use step 8 for a partial backup if necessary. Review the exact external code before approving step 7. If approval is unavailable stop at the single-system result. Never label it paired.
5. Check both systems completed all three routes. Save step 8 trial ZIP and digest. Stay in the same verified session for steps 9–10. Expect Offline review ready, paired mode, per-route reports and a second ZIP containing analysis.json, revisions.json, paired.json and index.html. Verify candidate direction and separate proxy results.
6. Step 11 is optional for independent human reviews. Do not invent agreement or keep a paid machine running for reviewers. Step 12 generates the publication ZIP with both summaries and both figures. Use the [offline workflow](https://github.com/bhaashik/BhaashikMTFinetuning/blob/refactor/parallel-data/docs/publication.md) for delayed work.
7. On the receiving computer verify every downloaded archive separately. Paste its actual local path. Compare each checksum with the recorded digest.

```bash
read -r -p "Received ZIP path: " ZIP
sha256sum "$ZIP"
python -m zipfile -t "$ZIP"
```

A damaged ZIP, wrong revision, unexpected overlap or missing route blocks the corresponding comparison. Preserve the original trial and recover from verified copies. Treat all generated archives, dashboards and reviewer files as private corpus data.

### G06 · End paid compute
- [ ] Confirm private backups are readable. Stop monitors, notebook kernels, background jobs and terminals. Use the Studio machine menu to stop or sleep the GPU. Verify the dashboard shows no running GPU, check for independent jobs and review teamspace usage after billing updates. Record duration, credits and any ongoing storage charges. If uncertain, check with the team owner before launching another machine. Switch to CPU for review and stop that too when finished.

## 5. Decide what can merge

### D01 · Inspect every proposed diff on CPU
- [ ] Restore LAB. Run on a CPU Studio or private local clone. Fetch updates without switching branches. Compare with the C03 record. Do not paste private paths or content into an issue.

```bash
for r in "$PY" "$EMB" "$MT"; do
  echo "$r"
  git -C "$r" fetch origin
  git -C "$r" status --short --branch
  git -C "$r" rev-parse HEAD origin/main '@{upstream}'
  git -C "$r" diff --stat origin/main...HEAD
  git -C "$r" diff --name-status origin/main...HEAD
  git -C "$r" diff --check origin/main...HEAD
done
```

Candidate HEAD must match the tested SHA and upstream. Inspect any new main changes before integration. Review every changed file and all commits for private text, credentials, archives, model files, notebook output, personal paths and real examples. Resolve whitespace findings separately. Do not use a clean working tree as proof of safe history. If either tip changed, retest the actual proposed integration in an isolated branch. Keep branch-specific install instructions accurate in each PR and recheck them against the intended post-merge branch.

### D02 · Record a decision per component
- [ ] Use PASS, FAIL, BLOCKED or N/A per check. Record the exact candidate, main SHA, tester, UTC time, hardware, expected versus observed result, sanitized evidence reference, owner and retest date. Missing evidence stays pending.

| Proposed change | Required evidence | Hold when |
|---|---|---|
| PyAlign editor and release | C05–C09, saved history, exact approved rows | Wrong approval, altered IDs or dropped gaps |
| EmbedAlign proposals and trace | C06–C09, inspect segment IDs, document trace tests | Broken trace or unexpected duplicate handling |
| Shared interchange | C06–C09 across all three exact revisions | Any checksum bypass, skipped exchange or mismatched counts |
| Neural alignment and embedding code | C10 and G03 plus workload-specific validation for larger claims | Silent CPU fallback, invalid scores or incomplete target workload |
| MT lessons, reporting and recovery | C09–C14, G02–G04 for GPU support | Restart from zero, missing rows, incorrect tables or figures |
| Hosted R1 workflow | G05–G06 and authorized independent review | Incomplete paired trial, unverified inputs or missing safeguards |
| Documentation and installation | C01–C05, follow each affected command from a fresh clone | Wrong branch, stale dependency or missing artifact |

A security or privacy failure blocks affected changes regardless of pass counts. Separate independently passing documentation or CPU-only work from pending GPU experiments. Coordinate changes to shared file formats across repositories. Require D01 and review of the actual integration diff for every recommendation. This checklist does not merge, publish or authorize a release.

| Repository | Tested SHA / main SHA | Recommend, split, hold | Scope, evidence, blocker and owner |
|---|---|---|---|
| PyAlign | | Pending | |
| EmbedAlign | | Pending | |
| MT | | Pending | |
