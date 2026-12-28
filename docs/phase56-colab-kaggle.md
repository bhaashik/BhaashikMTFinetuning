# Phase 5.6 on Colab, Kaggle, Lightning AI and local GPUs

## Select the matching cohort

Use **R1** for new trials. This is a reconstructed, pending development
set. Its historical membership is unknown. Compare only R1 runs with
matching model revisions and settings. Never use R1 to report held-out
test performance or to fit models. Use the original Phase56.ipynb and
bmm-dev.zip together only for a separate historical replay.

Before uploading, verify the ZIP or the directory containing its manifest
from the MT checkout. This command needs only Python and prints counts
without displaying sentences.

```sh
python scripts/ui/launch.py verify-r1 /private/bmm-dev-r1.zip
```

See the [reconstruction and isolation rules](phase56-r1.md). Keep the
source archive, queues and plan off GPU hosts. Upload only the development
bundle and clean notebook to an authorized private runtime.

## Reference settings

Start with Colab, Lightning AI or local CUDA. Leave both revision strings
empty for the first reference run and save the two hashes from cell 5.
Use those same hashes everywhere else. Kaggle always requires both.
The examples below assume Colab is the reference.
Each run translates the same 567 pending development examples into Hindi.
The notebook embeds the inference modules from commit `a0feb8a`. No project
checkout or GitHub credentials are needed. GPU time, internet access and
space for both pretrained checkpoints are required.

## Prepare once

1. Download [Phase56-R1.ipynb](https://github.com/bhaashik/BhaashikMTFinetuning/blob/refactor/parallel-data/notebooks/Phase56-R1.ipynb)
   using **Download raw file**. Use the same clean notebook on every host.
2. Obtain the private `bmm-dev-r1.zip` from the corpus maintainer. Keep the
   filename and contents unchanged. The notebook checks the expected ZIP
   digest or individual file digests for an extracted dataset. The notebook contains
   no corpus rows. Only use hosts authorized for this corpus.
3. Sign in to Hugging Face. Review the terms and obtain any required access
   for [NLLB-200 distilled 600M](https://huggingface.co/facebook/nllb-200-distilled-600M)
   and [IndicTrans2 Indic-to-Indic distilled 320M](https://huggingface.co/ai4bharat/indictrans2-indic-indic-dist-320M).
4. Create a [read token](https://huggingface.co/settings/tokens) with access
   to both models. Enter it only in the hidden prompt in cell 5. Keep all
   saved notebook versions, inputs and outputs private. Predictions include
   the original text and references.

| Source | Rows | Documents | NLLB | IndicTrans2 processing |
|---|---:|---:|---|---|
| Bhojpuri | 228 | 13 | Native | Maithili proxy |
| Maithili | 285 | 7 | Native | Native |
| Magahi | 54 | 4 | Native | Maithili proxy |

The proxy changes only the model processing tag. Interpret those two
results separately. This is development inference with four beams and a
128-token limit. No training or held-out test data is needed.

## Colab

1. Open [Colab](https://colab.research.google.com/). Choose **File → Upload
   notebook** and select `Phase56-R1.ipynb`. Keep sharing restricted.
2. Under **Runtime → Change runtime type**, select an NVIDIA GPU such as
   T4. Connect and run **cell 1** to install dependencies. Restart the
   session after installation. Continue at cell 2 instead of running all cells.
3. In the Files sidebar upload `bmm-dev-r1.zip` to `/content/bmm-dev-r1.zip`.
4. In **cell 2** leave both revision strings empty for the first run.
   Keep `BATCH = 4` and `TRIAL = 'trial-01'`. Run it and check that it
   prints the GPU name and a directory under `/content`.
5. Run **cell 3** to stage the embedded modules. Wait for **Runner ready**.
6. Run **cell 4** to validate the input and score the source-copy control.
   Confirm the three row counts above before downloading weights.
7. Run **cell 5**, enter the read token and wait for both downloads.
   Save both printed 40-character revision hashes with their model names.
   They are also stored in `revisions.json` under `revisions`.
8. Run **cell 6** for NLLB. Confirm all three counts. If time is limited,
   run cell 8 now to download a partial backup, then continue at cell 7.
9. Review the custom IndicTrans2 code at the revision link printed by
   cell 5. Only if you approve running it, set `APPROVE_INDIC_CODE = True`
   in **cell 7** and execute it. Check all three counts again.
10. Run **cell 8**. Save `phase56-r1-colab-trial-01-complete.zip` and its
    printed SHA-256 before releasing the GPU. If the download does not
    start, download the ZIP from the Files sidebar under `/content`.

## Kaggle

1. In [Kaggle Datasets](https://www.kaggle.com/datasets), create a **private**
   dataset from `bmm-dev-r1.zip`. Verify visibility before creation. Kaggle
   may extract the ZIP automatically. Keep the directory structure intact.
2. Open [Kaggle Code](https://www.kaggle.com/code), create a private notebook
   and use **File → Import Notebook** to import the clean `Phase56-R1.ipynb`.
3. Select an available GPU accelerator and enable Internet in notebook
   settings. Use **Add Input** to attach your private dataset. Check that
   it appears under `/kaggle/input`. Avoid attaching unrelated datasets.
4. Run **cell 1**, restart the kernel and continue at **cell 2**.
5. Set `NLLB_REV` to the Colab `nllb` hash and `INDIC_REV` to the
   `indictrans2` hash, each inside quotes. Use the same batch size and
   trial ID as Colab. Run the cell and verify the GPU and working path.
6. Run **cells 3 and 4** in order. Confirm the same three counts.
7. Run **cell 5**, enter the token at the prompt and check the printed
   revisions against Colab. Wait for both downloads.
8. Run **cell 6** for NLLB. After reviewing the pinned IndicTrans2 code,
   enable the approval switch in **cell 7** and run it. Verify both counts
   for each language.
9. Run **cell 8** and download `phase56-r1-kaggle-trial-01-complete.zip`
   via the displayed link or from `/kaggle/working`. Save its printed
   SHA-256 before stopping the session. Keep the outputs private.

## Lightning AI Studio

1. Sign in to [Lightning AI](https://lightning.ai/). Create a private
   Studio or use a Studio whose members are authorized to see the corpus.
   Check storage, GPU credits and the idle shutdown setting.
2. In the Studio file browser, create a private folder outside any Git
   checkout, for example `/teamspace/studios/this_studio/bmm-private`.
   Upload the clean notebook and `bmm-dev-r1.zip` there. Use the actual
   folder path shown by your Studio.
3. Select an NVIDIA GPU in the machine selector. Wait for the switch to
   complete, then open the notebook and choose a Python kernel with
   CUDA-enabled PyTorch. Confirm `nvidia-smi` works in the Studio terminal.
4. Run **cell 1** and restart the kernel. Continue from **cell 2**.
   Leave `HOST = 'auto'` if detection works. Set `HOST = 'lightning'`
   to override it. Set `WORK_DIR` to the private folder above if the
   kernel starts elsewhere. With an empty `DATA_PATH`, the notebook
   expects `bmm-dev-r1.zip` directly inside that folder.
5. Paste the two reference hashes into `NLLB_REV` and `INDIC_REV`.
   Match the reference batch size and trial ID. Run **cell 2** and check
   for `lightning`, a GPU name and the intended private path. Correct the
   settings and rerun cell 2 before continuing if necessary.
6. Run **cells 3 and 4**. Check for **Runner ready** and row counts
   228, 285 and 54. Run **cell 5** with the read token at the hidden
   prompt. Confirm the printed revisions match the reference.
7. Run **cell 6** for NLLB. Optionally run cell 8 for a partial backup.
   Review the linked custom code before setting `APPROVE_INDIC_CODE = True`
   and running **cell 7**. Check both models completed all three routes.
8. Run **cell 8**. In the Studio file browser download
   `phase56-r1-lightning-trial-01-complete.zip` from the printed directory
   and save the printed digest. Stop the GPU machine after confirming
   the transfer. Closing the notebook alone may leave the machine running.

## Local NVIDIA GPU

1. Use a private directory outside source control and cloud sync. The
   following commands target Linux or WSL2 with NVIDIA GPU support.
   Run `nvidia-smi` to verify the driver and available memory. Install
   Python 3.11 or 3.12 and create a dedicated environment.

   ```bash
   mkdir -p "$HOME/bmm-private"
   cd "$HOME/bmm-private"
   python3.11 -m venv .venv
   source .venv/bin/activate
   python -m pip install --upgrade pip
   python -m pip install jupyterlab ipykernel
   ```

2. Use the [PyTorch installer](https://pytorch.org/get-started/locally/)
   to select your OS, pip and a CUDA build supported by your driver.
   Run its install command inside the activated environment. Verify CUDA
   and register the kernel. If the first command fails, fix driver or
   PyTorch compatibility before starting Jupyter.

   ```bash
   python -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name())"
   python -m ipykernel install --user --name bmm56 --display-name "BMM 5.6 GPU"
   python -m jupyter lab
   ```

3. Open the local Jupyter URL privately. Upload or copy the notebook and
   ZIP to the private directory. Select **BMM 5.6 GPU** as the kernel.
   Run **cell 1** and restart the kernel. Internet access is required
   for package installation and the checkpoint downloads in cell 5.
4. In **cell 2** set `HOST = 'local'` or keep automatic detection.
   Set `WORK_DIR = '~/bmm-private'` for the example above. To keep data on
   another disk, set `DATA_PATH` to the absolute ZIP path or the extracted
   directory containing `manifest.json`. Empty paths use the current
   kernel directory for work and the ZIP in that work directory.
5. Paste both reference revisions and match the batch size and trial ID.
   Run **cell 2**. Verify the local GPU name and output path. Run **cells
   3 and 4** and verify the row counts in the table. Run **cell 5**,
   enter the read token and confirm both revisions.
6. Run **cell 6**. Review the IndicTrans2 implementation at the printed
   revision. If approved, set the cell 7 switch to true and run **cell 7**.
   Verify three routes per model. Run **cell 8** and save the printed hash.
7. In the private work directory verify the archive, then shut down
   Jupyter and deactivate the environment.

   ```bash
   sha256sum phase56-r1-local-trial-01-complete.zip
   python -m zipfile -t phase56-r1-local-trial-01-complete.zip
   ```

## Return results for comparison

1. Open each ZIP locally. Expect `revisions.json` and the directories
   `copy/`, `nllb/` and `indictrans2/`. Each should contain `runtime.json`,
   `report.json` and predictions for all three sources. A complete filename
   indicates all three reports exist. The evaluator checks their integrity.
2. Attach the original ZIPs and their printed digests to the private
   experiment conversation. Send each archive as it finishes.
   Never include credentials or model weights. Keep archives outside Git.
3. Request paired BLEU and chrF++ by language, document bootstrap intervals,
   error analysis and cross-host prediction checks. The standalone notebook
   leaves the bootstrap to the evaluator. For local analysis extract each
   archive into its own folder and follow the [paired evaluation protocol](bmm-experiments.md).

## Recovery

- **CUDA unavailable** — select a GPU and reconnect. Repeat setup in a fresh runtime.
- **HTTP 401 or 403** — verify model approval and token permissions for both checkpoints.
- **Input rejected** — check the upload filename, private dataset attachment
  and original bundle version. Do not disable checksum checks.
- **GPU memory exhausted** — set `BATCH = 2` and `TRIAL = 'trial-02'`
  on every host. Reuse the pinned revisions and rerun from cell 2.
- **Interrupted model run** — use cell 8 while the session is available.
  A partial archive preserves finished reports. Rerun the failed cell in
  the same session if possible. Completed reports are reused, so choose
  a fresh trial for changed settings. For a new runtime repeat setup.
- **Installation or custom code failure** — return the partial archive if
  available and the failing cell number with a credential-free traceback.
