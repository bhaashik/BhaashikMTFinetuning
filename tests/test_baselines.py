import json
import pytest
from bhaashik.baselines import run, SOURCES, TARGET
from bhaashik.data import file_hash, write_json, read_jsonl
from bhaashik.controlled import controlled
from bhaashik.model_comparisons import _write_predictions


def test_dev_matrix(tmp_path, monkeypatch):
    root = tmp_path / "queues"
    hashes = {}
    for src in SOURCES:
        name = src + "-" + TARGET + "/dev-pending.jsonl"
        path = root / name
        path.parent.mkdir(parents=True)
        path.write_text(
            json.dumps(
                dict(
                    id=src,
                    document_id=src,
                    source="x",
                    target="y",
                    source_lang=src,
                    target_lang=TARGET,
                )
            )
        )
        hashes[name] = file_hash(path)
    write_json(
        root / "manifest.json",
        dict(format="bhaashik.review-batches/1", plan_sha256="a", sha256=hashes),
    )
    with pytest.raises(ValueError):
        controlled(root, tmp_path / "forbidden", steps=1)
    with pytest.raises(ValueError):
        run(root, tmp_path / "bad", indic=root)
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}")
    (model / "weights.bin").write_bytes(b"mock")

    def fake(path, dest, src, tgt, **kwargs):
        assert src == "mai_Deva" and tgt == TARGET
        _write_predictions(read_jsonl(path), ["x"], dest)

    monkeypatch.setattr("bhaashik.baselines.run_indictrans2_dev", fake)
    a = run(root, tmp_path / "native", indic=model, allow_code=True)
    assert (
        a["routes"]["bho_Deva"]["systems"]["indictrans2"]["status"]
        == "unsupported-native"
    )
    b = run(root, tmp_path / "explicit", indic=model, allow_code=True, proxy="mai_Deva")
    assert b["routes"]["mag_Deva"]["systems"]["indictrans2"]["status"] == "proxy"
    assert b["routes"]["mai_Deva"]["systems"]["indictrans2"]["status"] == "native"
    path.write_text("changed")
    with pytest.raises(ValueError):
        run(root, tmp_path / "changed")


def test_indic_processor_batch_path(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace
    from bhaashik.model_comparisons import run_indictrans2_dev

    class Processor:
        def __init__(self, inference):
            assert inference

        def preprocess_batch(self, texts, src_lang, tgt_lang):
            assert src_lang == "mai_Deva" and tgt_lang == TARGET
            return texts

        def postprocess_batch(self, texts, lang):
            assert lang == TARGET
            return texts

    class Stub:
        @classmethod
        def from_pretrained(cls, name, trust_remote_code):
            assert trust_remote_code
            return cls()

        def to(self, device):
            return self

        def eval(self):
            return self

        def __call__(self, texts, **options):
            assert options["max_length"] == 12 and texts == ["abc"]
            return SimpleNamespace(to=lambda device: {"tokens": texts})

        def generate(self, tokens, num_beams, max_new_tokens):
            assert num_beams == 2 and max_new_tokens == 12
            return tokens

        def batch_decode(self, tokens, skip_special_tokens):
            return ["xyz"] * len(tokens)

    monkeypatch.setitem(
        sys.modules,
        "IndicTransToolkit.processor",
        SimpleNamespace(IndicProcessor=Processor),
    )
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(AutoModelForSeq2SeqLM=Stub, AutoTokenizer=Stub),
    )
    path = tmp_path / "src"
    path.write_text(json.dumps(dict(id="1", source="abc", target="z")))
    dest = tmp_path / "predictions"
    run_indictrans2_dev(
        path, dest, "mai_Deva", TARGET, allow_remote_code=True, beams=2, token_limit=12
    )
    assert read_jsonl(dest, predictions=True)[0]["prediction"] == "xyz"
