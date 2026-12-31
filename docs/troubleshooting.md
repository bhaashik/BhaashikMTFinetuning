# Troubleshooting the translation workflow

Use the [manual testing checklist](manual-testing.md) to reproduce an issue with the public pilot or invented examples. Record the step ID, branch, commit, device and sanitized error. Keep detailed logs private.

Start with the earliest failing step. Preserve the original archive, hashes
and trial settings. If requesting help, give the step, host, package versions
and sanitized error message. Remove tokens, sentences, reviewer names,
private paths and notebook outputs. Revoke any exposed token.

## Setup and runtime

| Symptom | Check and recovery |
|---|---|
| Missing module or wrong Python | Print `sys.executable` in the kernel. Install with `%pip` there and restart it. In a terminal use `python -m pip check` in the active environment. |
| Toy02 tries to download dependencies | Preinstall `sacrebleu==2.4.3`, `"numpy>=1.26,<3"` and `"matplotlib>=3.7,<4"` in that kernel, then restart. Toy01 needs only Python. |
| CUDA unavailable | Run `nvidia-smi` and confirm `torch.cuda.is_available()` in the actual kernel. Select the GPU first, then restart with CUDA PyTorch. Keep the step 2 guard intact. |
| Lightning only offers CPU or asks for payment | Check the active team, credits and machine permissions. Use the [CPU path](phase56-quickstart.md#cpu-installation) until GPU access and cost are authorized. See [Lightning setup](lightning-setup.md). |
| GPU out of memory | Stop other workloads you own. Restart and use batch 2, then 1 with a fresh trial ID each time. Repeat every compared host at the same setting. Keep the pinned revisions, beams and length limit. |
| Disk full or session ending | Save completed reports with step 8 first. Verify the received ZIP. Check both work and cache disks before resuming. Do not discard the only copy of a trial. |

## Data, permissions and reproducibility

- **Wrong ZIP or checksum.** Run `python scripts/ui/launch.py verify-r1 /private/bmm-dev-r1.zip`.
  Expect 228, 285 and 54 rows. Use the original private ZIP or its
  intact extracted root. Keep historical bundles separate. Never edit a
  stored digest. The [R1 protocol](phase56-r1.md) explains the limits.
- **Git destination rejected.** Choose a new private path outside the
  checkout, including worktrees and symlinks. Set WORK_DIR before step 2.
- **HTTP 401 or 403.** Confirm both model terms and read access in the
  token owner's account. Check Internet access. Use the hidden prompt only.
  Kaggle needs both full revision hashes, even on its first run.
- **IndicTrans2 approval required.** Read the code at the pinned revision
  before opting in. If you decline, leave approval off, save the NLLB
  partial trial and set MODE to nllb in step 10.
- **Changed snapshot, missing report or mismatched inputs.** Check TRIAL,
  cohort, host and revisions. Restore matching files or rerun into a fresh
  trial. Never merge rows by position, edit a checksum or relabel a proxy.
- **No browser download.** Use the host file browser at the printed path.
  Compare SHA-256 and run `python -m zipfile -t FILE.zip` on the received
  file. A partial archive supports only completed systems.

## Analysis, writing and review

1. For a step 8 ZIP, extract privately and select a model directory with
   report.json and route predictions. For a step 10 ZIP use analysis.json.
   A development input ZIP and paired.json are different formats.
2. For missing document intervals check independent unit counts. A single
   unit cannot provide an interval. Restore real document metadata. Never
   manufacture extra independent units.
3. Open index.html in a trusted local browser. If it appears blank in a
   notebook preview, extract first and open the actual file. Export each
   reader's JSON before closing. For a mismatched analysis ID use the
   original dashboard and its matching analysis.json. Do not edit IDs.
4. For a missing publication action rebuild the toolkit with
   `python scripts/package_analysis.py /private/new-kit.zip`. Install its
   requirements. For missing Matplotlib in a checkout run
   `python -m pip install -e ".[publication]"`. Set MPLCONFIGDIR to a
   writable private cache directory if needed.
5. If a summary fails its checksum, rebuild the analysis from the verified
   trial. Supply a new output directory. If figures are missing, keep both
   PNGs beside the report and compile from that folder. For missing TeX
   packages use the [compilation instructions](publication.md#read-the-four-outputs).
   The Markdown version works without TeX.

## Notebook publication ZIP

- **Step 12 reports a changed trial.** Confirm the kernel, mode, host, batch
  and pinned revisions. Rerun step 10 in the matching session. For saved
  outputs use the [portable workflow](publication.md#from-the-portable-evaluation-zip).
- **Review statistics are missing.** Each new step 10 clears the prior
  review selection. Run step 11 with matching exports, then run 12 again.
  In Toy02 repeat steps 5 and 6 with the original toy examples.
- **Charts fail after upgrading an older notebook.** Reinstall dependencies
  from the updated setup cell and restart. Stage the new embedded generator
  in step 9 before generating Phase 5.6 results.
