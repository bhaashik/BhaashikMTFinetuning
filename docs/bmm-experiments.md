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
