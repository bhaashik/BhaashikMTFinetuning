# Matched development experiments for Bhojpuri, Maithili and Magahi to Hindi

## Baselines

Install the MT training extras. For IndicTrans2 also install the compatible
IndicTransToolkit and review the model implementation before enabling custom
code. Obtain authorized local snapshots of facebook/nllb-200-distilled-600M
and ai4bharat/indictrans2-indic-indic-dist-320M. Preserve the model card,
revision and terms with each snapshot. Use paths to the actual snapshot
directories. The runner records hashes of weight, config, code and tokenizer
files. It does not authenticate a model's origin.

| Source | NLLB | IndicTrans2 Indic-to-Indic |
|---|---|---|
| bho_Deva | Native | No native tag |
| mai_Deva | Native | Native |
| mag_Deva | Native | No native tag |

Choose either the PyAlign batches folder with its manifest for provisional
diagnostics or the reviewed [recipe bundle](data.md) for experiments.
All three route directories must be present. Only dev files are evaluated.

```sh
python -m bhaashik.baselines queues copy-control
python -m bhaashik.baselines jobs nllb-dev --nllb /models/nllb --limit 128
python -m bhaashik.baselines jobs indic-dev --indic /models/indic --allow-code --limit 128
python -m bhaashik.baselines jobs proxy-dev --indic /models/indic --allow-code --proxy mai_Deva --limit 128
```

The explicit proxy experiment feeds the original Bhojpuri or Magahi
source through the Maithili processing route. References, tags and IDs
stay unchanged. Compare it separately. No proxy is chosen by default.
The unmodified native Maithili route also runs in this condition.
Without a checkpoint option only the copy control runs.

Use fresh destinations. The runner checks dev hashes and language tags,
retains output IDs, writes predictions and reports case-sensitive BLEU
and chrF++ with signatures. Compare systems on identical input hashes.
Check the processing tag and status, especially for proxies. A token
limit of 128 applies to input length and new generation tokens. Equal
token limits can truncate different amounts of text across tokenizers.
Inspect source coverage with EmbedAlign's mt_diagnostics module.

## NLLB LoRA comparisons

Use jobs generated from the same frozen reviewed release and a local
checkpoint. Training refuses pending review queues. Keep test data closed
during selection. These examples use 100 optimizer updates for each run.
Choose the budget before comparing scores.

```sh
python -m bhaashik.controlled jobs full --steps 100 --seed 42 --quality all
python -m bhaashik.controlled jobs filtered --steps 100 --seed 42 --quality consistent
```

Each invocation runs the untouched checkpoint and four fresh LoRA fits,
one per language and one pooled. The source tag on each row controls
multilingual tokenization. Unchanged settings include seed, starting
weights, optimizer steps, batch size, accumulation, learning rate, rank,
generation beams and token limit. Intrinsic exposure per language differs
in the pooled condition. Each bilingual run has the same update budget
as the pooled run, so the three bilingual runs together cost more.
Repeat across seeds for meaningful estimates.

The consistent condition excludes training rows with a character length
ratio above three or unequal sorted numeric sequences. It leaves dev
unchanged. This is a sensitivity analysis. A valid paraphrase can trigger
either heuristic. Review excluded IDs, per-route row counts, input hashes
and per-direction score changes in comparison.json and the run manifests.
Quality filtering and the associated reduction in dataset size both
affect scores. The runner never applies the filter to pending proposals.

For document-level paired bootstrap, use the existing evaluator on matched
predictions. At least two independent documents are required.

```python
from bhaashik.evaluation import evaluate
evaluate("full/multilingual/mai_Deva.jsonl", "mai-paired.json",
         baseline="full/mai_Deva/mai_Deva.jsonl", samples=1000, seed=42)
```

Use PyAlign's preferences command for independent blind judgments on the
same two files. Keep the private answer key separate. Only after deciding
the protocol and final model should test references be used.

## Evidence from the implementation run

The source-copy control ran on all 567 pending development examples.
The [corpus report](BMM-CORPUS-REPAIR.md) records the scores. No approved
training release or pretrained weights were available in this run.
Offline checks used a tiny random model with NLLB tokenization, synthetic
sentences and three updates per fit in both quality conditions. Tests
also used stubbed IndicTrans2 components to exercise routing and batching.
These results establish software execution only. They cannot establish
pretrained translation quality or determine a winning model.

## Phase 5.5 GPU protocol

Use [05_bmm_gpu](https://github.com/bhaashik/BhaashikMTFinetuning/blob/refactor/parallel-data/notebooks/05_bmm_gpu.ipynb) unchanged across hosts.
This protocol measures pretrained development inference. Pending references
support diagnostics only. Keep the controlled training workflow above on
reviewed releases and keep test data off these machines.

1. In PyAlign run `python -m bhaashik.align.dev_bundle queues bmm-dev.zip`.
   Verify the same SHA-256 on each machine. Treat both the input and
   prediction archives as private corpus data. Use local CUDA if external
   processing is prohibited. Never commit them or publish notebook outputs.
2. Select a CUDA GPU and a private workspace. Check quota, storage for both
   snapshots and session limits. Use the same checkout commit and Python
   version everywhere. In a clean environment install with
   `python -m pip install '.[train]'`. For IndicTrans2 also install
   IndicTransToolkit, run `python -m pip check` and restart the kernel.
   Preserve the resolved package versions. Use separate kernels if needed.
3. Run the copy control first. On the Phase 4 queues expect 228 Bhojpuri,
   285 Maithili and 54 Magahi rows. Select local model directories or pin
   full Hub commit IDs in the notebook. Accept any model terms in advance.
   For gated downloads expose HF_TOKEN privately to the kernel only during
   download. Prefer staged snapshots with no secrets available during
   custom code execution. Review the checkpoint code before opting in.
4. Run each model cell independently. Enable the explicit Maithili proxy
   for three IndicTrans2 outputs, preserving the original corpus tags.
   Without this flag only Maithili runs for IndicTrans2. Never pool proxy
   and native scores. Use four beams, batch size four and limit 128 across
   hosts. If memory runs out, reduce batch size across all comparable runs
   with a fresh trial ID. Completed model directories are protected.
5. Archive each trial before stopping the instance. Check runtime.json for
   device, detected host, selected profile, library versions and elapsed
   time (including loading and hashing). Compare per-route BLEU and chrF++
   and run EmbedAlign's platform_audit on extracted directories. Investigate
   prediction differences before interpreting model comparisons.

| Host | Private input and output |
|---|---|
| Colab | Select GPU under runtime type. Upload the ZIP to /content and download trial archives before disconnecting. |
| Kaggle | Enable GPU. Attach a private dataset under /kaggle/input/bmm-dev or adjust bundle. Write to /kaggle/working. Keep saved versions private. |
| Lightning AI Studio | Switch the Studio machine to GPU. Use /teamspace/studios/this_studio or adjust work to the mounted workspace. |
| Local | Use a CUDA-enabled PyTorch build. Start in the private directory containing the ZIP or set absolute paths. |

Equivalent CLI after installation, using local snapshot directories on any host

```bash
python -m bhaashik.gpu_experiments bmm-dev.zip trial/copy
python -m bhaashik.gpu_experiments bmm-dev.zip trial/nllb --nllb /models/nllb
python -m bhaashik.gpu_experiments bmm-dev.zip trial/indictrans2 --indic /models/indic --allow-code --proxy mai_Deva
```

The CLI also accepts original queue or reviewed recipe directories.
Use identical input representations throughout a comparison. The host
override labels a run without provisioning hardware. CPU model execution
requires explicit --allow-cpu for smoke testing. All previous baselines
and controlled commands retain their defaults.

## Phase 5.6 paired GPU evaluation

For the standalone R1 notebook, follow the [Colab, Kaggle, Lightning AI and local GPU guide](phase56-colab-kaggle.md). That notebook saves private predictions for subsequent evaluation with the command below.

Use the same private development ZIP for both models. Enable the Maithili
proxy in the IndicTrans2 cell for the full three-pair experiment. The standalone R1 notebook saves model reports and predictions.
Run the command below after extracting the complete archive. The separate
05_bmm_gpu notebook can also write paired.json during its own workflow.
Keep historical and R1 comparisons separate, even when row counts match.

```bash
python -m bhaashik.paired_gpu trial/nllb trial/indictrans2 trial/paired.json --samples 1000 --seed 42
```

Read each route separately. The report recomputes BLEU and chrF++ from the
predictions. It includes the source-copy control and NLLB baseline scores.
Positive deltas favor IndicTrans2. The percentile intervals use paired
resampling of whole documents with replacement. The pending Phase 4 bundle
has 13 Bhojpuri, 7 Maithili and 4 Magahi document IDs. Especially with four
units, uncertainty estimates can be unstable. Use the results for diagnosis
only until references are adjudicated. Only Maithili compares two native
routes. Keep the proxy outcomes separate.

Use trusted run directories. The evaluator checks reported CUDA metadata,
report and prediction hashes, settings, routes, inputs and paired record
content. These checks cannot authenticate hardware or prove weight origin.
Keep the original reports, pinned model revisions, runtime metadata and
input digest with each comparison. Compare hosts separately using EmbedAlign.
No GPU scores were available during implementation.
