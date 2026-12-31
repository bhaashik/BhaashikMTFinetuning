# Phase 5.6 CPU and GPU quickstarts

[Lightning terminal guide](lightning-terminal.md) covers CPU and GPU machines, cost comparisons, installation, training, checkpoint recovery and shutdown.

[Prepare publication tables and figures](publication.md) · [Troubleshooting](troubleshooting.md)

## Choose a setup

| Task | Machine | Start here |
|---|---|---|
| Learn with invented sentences | CPU | [CPU installation](#cpu-installation) |
| Score existing outputs, visualize errors, compare judgments | CPU | [CPU review](#cpu-review-after-inference) |
| Run the Phase 5.6 pretrained experiment | NVIDIA CUDA GPU | [GPU installation](#gpu-installation) |
| Choose an affordable Studio machine | CPU first | [Lightning free and paid setup](lightning-setup.md) |

## Training and fine-tuning on CPU

Use [Toy03 for full training](https://github.com/bhaashik/BhaashikMTFinetuning/blob/refactor/parallel-data/notebooks/Toy03-Training.ipynb)
or [Toy04 for LoRA](https://github.com/bhaashik/BhaashikMTFinetuning/blob/refactor/parallel-data/notebooks/Toy04-LoRA.ipynb).
Download the raw notebook and start a fresh kernel. Follow the
[training environment setup](lightning-terminal.md#3-install-from-the-refactor-branch)
for PyTorch and the training extras. The lighter installation below covers
Toy01 and Toy02. For a terminal restart exercise follow
[section 4](lightning-terminal.md#4-rehearse-training-and-recovery-on-cpu).
Use only the invented data in these lessons.

## CPU installation

Download [Toy01](https://github.com/bhaashik/BhaashikMTFinetuning/blob/refactor/parallel-data/notebooks/Toy01-Translation.ipynb)
and [Toy02](https://github.com/bhaashik/BhaashikMTFinetuning/blob/refactor/parallel-data/notebooks/Toy02-ErrorReview.ipynb)
with **Download raw file**. Each lesson is independent. Use a new kernel
for each. Toy02 embeds the evaluation code. Its invented translations
and simulated annotations are for learning only.

**Hosted notebooks.** Open a CPU session in Colab, Lightning Studio or
Kaggle. Upload or import the toy notebook and select a Python kernel.
No accelerator, Hugging Face account or corpus is required. Enable
Internet for missing dependencies. Toy01 needs only standard Python.
Toy02 installs SacreBLEU, NumPy and Matplotlib into a temporary directory as needed.

**Local computer.** Install [Python](https://www.python.org/downloads/)
3.11 or 3.12. Open a terminal in the folder containing the toy notebooks.
Run the following commands on Linux or macOS. On Windows PowerShell use
`py -3.12 -m venv .venv` and `.\.venv\Scripts\Activate.ps1` for the
first two lines.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install jupyterlab ipykernel
python -m pip install sacrebleu==2.4.3 "numpy>=1.26,<3" "matplotlib>=3.7,<4"
python -m pip check
python -m jupyter lab
```

Open Toy01-Translation.ipynb and run the cells in order. Expect 50% then
75% exact matches. Next run Toy02-ErrorReview.ipynb. If the kernel cannot
find the libraries, run `%pip install sacrebleu==2.4.3 "numpy>=1.26,<3" "matplotlib>=3.7,<4"`
in a scratch cell and restart. Use the private GPU workflow for real data.

## CPU review after inference

If you already have the step 10 review ZIP, extract it privately and open
index.html locally. No Python is needed to inspect charts or export ratings.

For a step 8 trial ZIP, compare its SHA-256 with the recorded digest first.
Extract the trusted ZIP into a fresh private directory outside Git. Extract
the separate Bhaashik-Evaluation.zip toolkit and open a terminal in the
folder containing launch.py. Activate the CPU environment above. Replace
the example paths with your actual private paths. Choose new output names.

```bash
python -m pip install -r requirements.txt
python launch.py --list
python dashboard.pyz /private/trial/nllb /private/single --system nllb
python compare-runs.pyz /private/trial/indictrans2 /private/pair --system indictrans2 --baseline /private/trial/nllb --baseline-system nllb
```

If you have no toolkit ZIP, build it with the [packaging instructions](analysis.md#build-a-portable-copy).

Use the single command for NLLB alone. The paired command needs both
completed folders from one matched trial. Open the generated index.html.
After two reviewers export JSON from that same dashboard, run

```bash
python review-stats.pyz /private/pair/analysis.json /private/agreement.json /private/A.json /private/B.json
```

Keep revisions.json. These commands do not rehash the original model
snapshots or generate the notebook's separate paired.json. For those
checks finish steps 9–10 in the original GPU session. A new CPU kernel
cannot resume the notebook's in-memory variables. See the
[analysis guide](analysis.md) for the checkout alternative.

## GPU installation

Use a Python kernel with CUDA PyTorch. In a scratch cell run

```python
import torch
print(torch.__version__, torch.cuda.is_available())
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0))
```

Proceed only if you see True and the intended GPU. Select the accelerator
before installing dependencies. On managed hosts keep the working CUDA
PyTorch build. On a local GPU follow the commands below. Step 1 installs
Transformers, SacreBLEU, Matplotlib, IndicTransToolkit and tokenizer dependencies in
the active kernel. Restart once, then continue at step 2. If the runtime
is replaced, repeat setup. Prepare [model access and the read token](phase56-colab-kaggle.md#prepare-once)
before using GPU time.

## Phase 5.6 R1 inference

For GPU inference use the [clean notebook](https://github.com/bhaashik/BhaashikMTFinetuning/blob/refactor/parallel-data/notebooks/Phase56-R1.ipynb) and the unchanged private `bmm-dev-r1.zip`. The [full guide](phase56-colab-kaggle.md) covers account checks, setup, recovery and downloads. Use a private host authorized for this corpus. The notebook needs Internet and a Hugging Face read token with access to both checkpoints, even for NLLB alone.

### Lightning AI Studio

Follow the [modest GPU guide](lightning-setup.md) for [free accounts](lightning-setup.md#free-account) or [paid accounts](lightning-setup.md#paid-account).

1. Sign in to [Lightning](https://lightning.ai/). Check team membership, credits, machine availability, hourly rate and spending limits. Your current Lightning account works if it can start a private Studio with an NVIDIA GPU. Check the actual quote before starting. Free credits and GPU availability vary. ChatGPT and Codex accounts do not supply Lightning credits.
2. Create a private Studio. Select a GPU and a CUDA PyTorch kernel. Verify CUDA using the [preflight](phase56-colab-kaggle.md#check-access-before-uploading). Upload both files to a private folder outside Git.
3. Set `HOST = 'lightning'` and `WORK_DIR` to that folder's absolute path. Follow the shared sequence below. Download both ZIPs from the Studio file browser. Stop the GPU machine and confirm its state.

### Google Colab

1. Upload the notebook at [Colab](https://colab.research.google.com/). Restrict sharing. Under Runtime → Change runtime type choose a GPU and connect. Check CUDA, run step 1, then use Runtime → Restart session.
2. After setup and restart, upload the data ZIP under `/content`. Set `HOST = 'colab'` and leave both paths empty.
3. Follow the shared sequence. Check both browser downloads or retrieve them from Files. Disconnect and delete the runtime after verifying your copies.

### Kaggle

1. Have both model revision hashes ready. Create a private notebook on [Kaggle](https://www.kaggle.com/code), import the notebook, enable Internet and select a GPU under Settings → Accelerator. Check CUDA, run step 1 and restart the kernel.
2. Attach only the private development dataset under `/kaggle/input`. Keep the extracted layout intact. Set `HOST = 'kaggle'`, leave paths empty and enter both hashes.
3. Run interactively. Download both ZIPs from `/kaggle/working` before stopping. Keep all versions and outputs private.

### Local NVIDIA GPU

1. Verify `nvidia-smi`. Create a private directory and a dedicated Python environment. Install JupyterLab and CUDA PyTorch using the [local setup commands](phase56-colab-kaggle.md#local-nvidia-gpu).
2. Install JupyterLab and ipykernel in a fresh environment as above. Before starting Jupyter use the [PyTorch selector](https://pytorch.org/get-started/locally/) for the compatible CUDA pip command in that environment. Verify with the GPU check above. Place both files in that directory and start JupyterLab there. Choose the CUDA kernel. Set `HOST = 'local'` and `WORK_DIR` to the private directory.
3. Follow the shared sequence, verify both ZIPs on disk and shut down Jupyter.

### Shared sequence

1. Run step 1 once, restart the kernel, then run step 2 with the host settings above. Keep batch 4 and trial-01. For a first reference on Lightning, Colab or local leave both revisions empty. For repeats and Kaggle supply both original 40-character hashes.
2. Run steps 3–4. Expect 228 Bhojpuri, 285 Maithili and 54 Magahi rows. Stop on any integrity error.
3. Run step 5. Enter the token only at the hidden prompt. Save both printed revisions. Run step 6 for NLLB.
4. Review the linked IndicTrans2 code at that revision before enabling step 7. For NLLB alone skip 7 and set `MODE = 'nllb'` in step 10.
5. Run step 8 for the trial archive. Run 9–10 for the separate private review ZIP before stopping the runtime. Verify both digests. Open the extracted index.html locally. Use optional step 11 for reviewer exports or run [offline review statistics](analysis.md#record-and-compare-human-judgments) later.
6. Run [step 12](publication.md#from-a-notebook) before ending the session for Markdown, LaTeX and two figures. Save the separate publication ZIP. With saved analysis.json you can also generate this package later on CPU.

R1 is pending development data. Keep all archives, dashboards and judgments outside Git. Treat Bhojpuri and Magahi proxy results separately.
