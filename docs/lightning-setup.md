# Lightning AI Studio on a modest GPU

[Lightning terminal guide](lightning-terminal.md) covers CPU and GPU machines, cost comparisons, installation, training, checkpoint recovery and shutdown.

Start with CPU practice. Rent a GPU only for the part that needs it.
A single NVIDIA T4 with 16 GB of video memory, **if offered**, is a
reasonable first machine to try for Phase 5.6 inference. This is a sizing
suggestion, not a tested minimum or a guarantee of availability. Compare
the price of other single CUDA GPUs with similar usable memory if the T4
is absent. These instructions cover one model at a time and no training.

## Start on CPU

1. Sign in at [Lightning AI](https://lightning.ai/). Select your teamspace.
   Check who can see its files, logs and saved notebooks. Create a private
   Studio and choose a CPU machine. Check CPU and storage charges too.
2. Open a Python notebook in the Studio. Choose a Python 3.11 or 3.12
   kernel and run the following scratch cell to find its working folder.

   ```python
   import sys, shutil
   from pathlib import Path
   print(sys.executable, sys.version)
   print(Path.cwd(), shutil.disk_usage(".").free // 2**30, "GiB free")
   ```

3. Upload Toy01-Translation.ipynb and Toy02-ErrorReview.ipynb using the
   file browser. Run Toy01 first. It needs only Python. Toy02 installs
   missing packages in temporary storage. If Internet will be disabled,
   run `%pip install sacrebleu==2.4.3 "numpy>=1.26,<3" "matplotlib>=3.7,<4"` while connected,
   restart the kernel and run Toy02. Expect three candidate exact matches
   out of four and a disagreement on bus1. No model token is needed.
4. For real work, verify corpus permissions before placing any private
   files in the Studio. Check access to both model repositories and prepare
   a read-only token. Set up a private persistent folder outside Git and
   note its absolute path. Ensure the work disk and model cache have room
   for both downloads and output copies. Back up files before switching
   machines. Temporary folders, Python environments and kernels may change.

## Free account

1. Check the current credit balance, expiration date and allowed machines
   in your account or team billing view. Inspect the GPU selector without
   starting a machine. Credits alone do not establish GPU eligibility.
2. Check whether credits apply to the quoted GPU and whether overages can
   charge a payment method. If an upgrade, payment or extra authorization
   is required, stay on CPU unless you intend to proceed with paid usage.
3. If covered, reserve time for setup, both downloads and saving results.
   Set idle shutdown and a separate reminder before credits expire.
   If access ends early, save the step 8 partial archive after NLLB.
   Otherwise use an authorized local GPU, Colab or Kaggle for inference.

## Paid account

1. Check [pricing](https://lightning.ai/pricing), your team budget and the
   selector's actual rate. Confirm the billing unit, storage charges and
   spending permissions. A subscription can still have metered usage.
2. Divide your compute budget by the quoted hourly rate in the same units.
   For example, six credits at two credits per hour would cover at most
   three hours before other charges. This example is arithmetic only.
3. Select one modest GPU. Set a spending cap if offered, idle shutdown and
   a reminder. A running job can prevent idle shutdown. Stop the machine
   explicitly after checking downloads.

## Switch to GPU

1. In the Studio machine selector choose the authorized NVIDIA GPU. Wait
   for it to start, reconnect the notebook and select a CUDA PyTorch
   kernel. Run `nvidia-smi` in the Studio terminal. Check the notebook too.

   ```python
   import torch
   print("PyTorch", torch.__version__, "CUDA build", torch.version.cuda)
   if not torch.cuda.is_available():
       raise RuntimeError("Check the Studio machine and selected Python kernel.")
   free, total = torch.cuda.mem_get_info()
   print(torch.cuda.get_device_name(0), "free / total GiB", free // 2**30, total // 2**30)
   ```

2. If torch is missing or CUDA is unavailable, try a GPU-ready Studio
   environment first. If managing your own kernel, choose the compatible
   pip CUDA build from the [PyTorch installer](https://pytorch.org/get-started/locally/).
   Run its install command using `%pip` in place of `pip` in the selected
   notebook kernel. Restart and repeat the check. Do not replace the
   hosted NVIDIA driver or remove the notebook's CUDA guard.
3. Upload the clean Phase56-R1.ipynb and authorized bmm-dev-r1.zip to
   your private directory. Run step 1 once on this kernel and restart.
   Edit the existing settings in step 2. Substitute the actual folder.

   ```python
   HOST = 'lightning'
   WORK_DIR = '/teamspace/studios/this_studio/bmm-private'
   DATA_PATH = ''  # Looks for bmm-dev-r1.zip inside WORK_DIR.
   BATCH = 4
   TRIAL = 'trial-01'
   ```

4. Leave both revision fields blank only for a first reference run.
   Otherwise paste both saved hashes. Run steps 2–4. Check host, GPU
   and counts 228, 285 and 54. Run step 5 and enter the read token only
   at the hidden prompt. Record both hashes. Step 6 runs NLLB. Save a
   partial backup at step 8 if needed. Review the pinned IndicTrans2 code
   before approving step 7. Run step 8 again for the complete ZIP.
5. **Out of GPU memory?** Close other workloads you own. Restart the
   kernel, set `BATCH = 2` and `TRIAL = 'trial-02'`, then repeat from
   step 2 with the same revisions. Try batch 1 with another fresh trial
   if needed. Keep four beams and the 128-token limit. Repeat matched
   comparisons at the same batch size on every host. If one example
   still fails, choose a GPU with more available memory.

## Finish and stop billing

- For the full in-session checks, retain the pinned snapshots and run
  steps 9–10 before switching machines. Download both ZIPs from WORK_DIR.
  Optionally run [step 12](publication.md#from-a-notebook) and download its separate ZIP.
  These calculations use CPU but the allocated GPU may still cost money.
- For a shorter GPU session, download the step 8 trial ZIP, save its
  printed digest and verify the received copy. Use the
  [CPU instructions](phase56-quickstart.md#cpu-review-after-inference)
  later. A partial ZIP supports analysis of a finished system only.
- Stop the GPU machine in Lightning and confirm it is stopped or back
  on CPU. Check usage and retained storage. Closing a tab can leave
  compute running. Keep every real archive and reviewer export private.
