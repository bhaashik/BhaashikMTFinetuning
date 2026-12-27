# Phase 5.6 on Colab and Kaggle

Run Colab first. Kaggle reuses the exact checkpoint revisions from Colab.
Each run translates the same 567 pending development examples into Hindi.
The notebook embeds the inference modules from commit `a0feb8a`. No project
checkout or GitHub credentials are needed. GPU time, internet access and
space for both pretrained checkpoints are required.

## Prepare once

1. Download [Phase56.ipynb](https://github.com/bhaashik/BhaashikMTFinetuning/blob/refactor/parallel-data/notebooks/Phase56.ipynb)
   using **Download raw file**. Use the same clean notebook on both hosts.
2. Obtain the private `bmm-dev.zip` from the corpus maintainer. Keep the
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
   notebook** and select `Phase56.ipynb`. Keep sharing restricted.
2. Under **Runtime → Change runtime type**, select an NVIDIA GPU such as
   T4. Connect and run **cell 1** to install dependencies. Restart the
   session after installation. Continue at cell 2 instead of running all cells.
3. In the Files sidebar upload `bmm-dev.zip` to `/content/bmm-dev.zip`.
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
10. Run **cell 8**. Save `phase56-colab-trial-01-complete.zip` and its
    printed SHA-256 before releasing the GPU. If the download does not
    start, download the ZIP from the Files sidebar under `/content`.

## Kaggle

1. In [Kaggle Datasets](https://www.kaggle.com/datasets), create a **private**
   dataset from `bmm-dev.zip`. Verify visibility before creation. Kaggle
   may extract the ZIP automatically. Keep the directory structure intact.
2. Open [Kaggle Code](https://www.kaggle.com/code), create a private notebook
   and use **File → Import Notebook** to import the clean `Phase56.ipynb`.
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
9. Run **cell 8** and download `phase56-kaggle-trial-01-complete.zip`
   via the displayed link or from `/kaggle/working`. Save its printed
   SHA-256 before stopping the session. Keep the outputs private.

## Return results for comparison

1. Open each ZIP locally. Expect `revisions.json` and the directories
   `copy/`, `nllb/` and `indictrans2/`. Each should contain `runtime.json`,
   `report.json` and predictions for all three sources. A complete filename
   indicates all three reports exist. The evaluator checks their integrity.
2. Attach the original ZIPs and their printed digests to the private
   experiment conversation. One host can be evaluated while the other runs.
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
  on both hosts. Reuse the pinned revisions and rerun from cell 2.
- **Interrupted model run** — use cell 8 while the session is available.
  A partial archive preserves finished reports. Rerun the failed cell in
  the same session if possible. Completed reports are reused, so choose
  a fresh trial for changed settings. For a new runtime repeat setup.
- **Installation or custom code failure** — return the partial archive if
  available and the failing cell number with a credential-free traceback.
