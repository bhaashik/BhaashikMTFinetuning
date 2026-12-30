# Phase 5.6 R1 GPU quickstarts

Use the [clean notebook](https://github.com/bhaashik/BhaashikMTFinetuning/blob/refactor/parallel-data/notebooks/Phase56-R1.ipynb) and the unchanged private `bmm-dev-r1.zip`. The [full guide](phase56-colab-kaggle.md) covers account checks, setup, recovery and downloads. Use a private host authorized for this corpus. The notebook needs Internet and a Hugging Face read token with access to both checkpoints, even for NLLB alone.

### Lightning AI Studio

1. Sign in to [Lightning](https://lightning.ai/). Check team membership, credits, machine availability, hourly rate and spending limits. Your current Lightning account works if it can start a private Studio with an NVIDIA GPU. Check the actual quote before starting. Free credits and GPU availability vary. ChatGPT and Codex accounts do not supply Lightning credits.
2. Create a private Studio. Select a GPU and a CUDA PyTorch kernel. Verify CUDA using the [preflight](phase56-colab-kaggle.md#check-access-before-uploading). Upload both files to a private folder outside Git.
3. Set `HOST = 'lightning'` and `WORK_DIR` to that folder's absolute path. Follow the shared sequence below. Download both ZIPs from the Studio file browser. Stop the GPU machine and confirm its state.

### Google Colab

1. Upload the notebook at [Colab](https://colab.research.google.com/). Restrict sharing, select a GPU runtime and connect.
2. After setup and restart, upload the data ZIP under `/content`. Set `HOST = 'colab'` and leave both paths empty.
3. Follow the shared sequence. Check both browser downloads or retrieve them from Files. Disconnect and delete the runtime after verifying your copies.

### Kaggle

1. Have both model revision hashes ready. Create a private notebook on [Kaggle](https://www.kaggle.com/code), import the notebook, enable Internet and select a GPU.
2. Attach only the private development dataset under `/kaggle/input`. Keep the extracted layout intact. Set `HOST = 'kaggle'`, leave paths empty and enter both hashes.
3. Run interactively. Download both ZIPs from `/kaggle/working` before stopping. Keep all versions and outputs private.

### Local NVIDIA GPU

1. Verify `nvidia-smi`. Create a private directory and a dedicated Python environment. Install JupyterLab and CUDA PyTorch using the [local setup commands](phase56-colab-kaggle.md#local-nvidia-gpu).
2. Place both files in that directory and start JupyterLab there. Choose the CUDA kernel. Set `HOST = 'local'` and `WORK_DIR` to the private directory.
3. Follow the shared sequence, verify both ZIPs on disk and shut down Jupyter.

### Shared sequence

1. Run step 1 once, restart the kernel, then run step 2 with the host settings above. Keep batch 4 and trial-01. For a first reference on Lightning, Colab or local leave both revisions empty. For repeats and Kaggle supply both original 40-character hashes.
2. Run steps 3–4. Expect 228 Bhojpuri, 285 Maithili and 54 Magahi rows. Stop on any integrity error.
3. Run step 5. Enter the token only at the hidden prompt. Save both printed revisions. Run step 6 for NLLB.
4. Review the linked IndicTrans2 code at that revision before enabling step 7. For NLLB alone skip 7 and set `MODE = 'nllb'` in step 10.
5. Run step 8 for the trial archive. Run 9–10 for the separate private review ZIP before stopping the runtime. Verify both digests. Open the extracted index.html locally. Use optional step 11 for reviewer exports or run [offline review statistics](analysis.md#record-and-compare-human-judgments) later.

R1 is pending development data. Keep all archives, dashboards and judgments outside Git. Treat Bhojpuri and Magahi proxy results separately.
