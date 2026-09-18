import json
from types import SimpleNamespace

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast

from src.edit_regen.data import spy
from src.edit_regen.data.contracts import TEN_M_PROFILE_SCHEMA
from src.edit_regen.data.registry import load_task_catalog


def _regen_tokenizer():
    vocab = {
        "[PAD]": 0,
        "[UNK]": 1,
        "[EOS]": 2,
        "[COPY]": 3,
        "Call": 4,
        "me": 5,
        "at": 6,
        "or": 7,
        "write": 8,
        "to": 9,
    }
    backend = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="[PAD]",
        unk_token="[UNK]",
        eos_token="[EOS]",
    )
    tokenizer.copy_token_id = tokenizer.convert_tokens_to_ids("[COPY]")
    tokenizer.padding_side = "left"
    return tokenizer


class _EncoderTokenizer:
    def __init__(self):
        self.texts = []

    def __call__(self, text, **kwargs):
        assert kwargs == {
            "add_special_tokens": True,
            "padding": False,
            "truncation": False,
        }
        self.texts.append(text)
        return {"input_ids": [101, 17, 102]}


def _row(tokens, tags):
    return {"tokens": tokens, "ent_tags": tags, "trailing_whitespaces": [], "labels": []}


def _write_fixture(path, rows):
    path.write_text(
        "".join(f"{json.dumps(row)}\n" for row in rows), encoding="utf-8"
    )


_VALID = _row(
    # Tokens carry their own trailing whitespace, and an annotated token is
    # exactly one placeholder, optionally followed by a space.
    ["Call ", "me ", "at ", "<PHONE_NUM>", " or ", "write ", "to ", "<EMAIL>", "."],
    ["O", "O", "O", "B-PHONE_NUM", "O", "O", "O", "B-EMAIL", "O"],
)


def _dataset(monkeypatch, tmp_path, rows, **kwargs):
    fixture = tmp_path / "spy.jsonl"
    _write_fixture(fixture, rows)
    monkeypatch.setattr(spy, "hf_hub_download", lambda **_: str(fixture))
    return spy.SPYEvalDataset(
        args=SimpleNamespace(),
        tokenizer=_regen_tokenizer(),
        dataset_name="fixture/spy",
        revision="fixture-revision",
        subset="legal_questions",
        data_file="spy.jsonl",
        **kwargs,
    )


def test_spy_substitutes_placeholders_and_aligns_exact_spans(
    monkeypatch, tmp_path, fixture_conditioning_profile
):
    encoder = _EncoderTokenizer()
    dataset = _dataset(monkeypatch, tmp_path, [_VALID], encoder_tokenizer=encoder)

    assert len(dataset) == 1
    assert dataset.source_record_count == 1
    assert dataset.skipped_record_count == 0
    # Reported under the shared taxonomy, not SPY's own label names.
    assert dataset.pii_types == ["EMAIL", "PHONE"]
    assert dataset.conditioning_profile_fields == TEN_M_PROFILE_SCHEMA.keys
    assert (
        dataset.conditioning_profile_serialization
        == TEN_M_PROFILE_SCHEMA.serialization
    )
    assert dataset.annotation_source == "placeholder_substitution"
    assert dataset.same_value_targets is True

    record = dataset.samples[0]
    text = record["text"]
    # Every marker is gone and every recorded span holds its own value exactly.
    assert "<PHONE_NUM>" not in text and "<EMAIL>" not in text
    values = {
        spy.LABEL_TYPES[pii_type]: value
        for pii_type, value in record["values"].items()
    }
    for pii_type, spans in record["spans_by_type"].items():
        for start, end in spans:
            assert text[start:end] == values[pii_type]
    # The unannotated tokens are reproduced verbatim, whitespace included.
    assert text.startswith("Call me at ")
    assert text.endswith(".")

    sample = dataset[0]
    assert set(sample["pii_positions"]) == {"EMAIL", "PHONE"}
    pii_positions = {
        position
        for positions in sample["pii_positions"].values()
        for position in positions
    }
    assert pii_positions
    # The union of pii_positions must equal the edit positions exactly: the
    # evaluator asserts this contract.
    edit_positions = {
        index
        for index, label in enumerate(sample["labels"])
        if label != dataset.copy_token_id
    }
    assert pii_positions == edit_positions
    assert all(
        sample["labels"][position] == sample["input_ids"][position]
        for position in pii_positions
    )
    assert sample["labels"][-1] == dataset.copy_token_id
    # Conditioned on a drawn 10M profile, never on the record's own values.
    assert sample["profile_id"] == fixture_conditioning_profile["source_id"]
    assert sample["encoder_input_ids"] == fixture_conditioning_profile["encoder_input_ids"]
    assert sample["encoder_attention_mask"] == [1, 1, 1]
    assert encoder.texts == []


def test_spy_repeats_one_value_per_type_within_a_record(monkeypatch, tmp_path):
    row = _row(
        ["Call ", "<PHONE_NUM>", " or ", "<PHONE_NUM>", "."],
        ["O", "B-PHONE_NUM", "O", "B-PHONE_NUM", "O"],
    )
    dataset = _dataset(monkeypatch, tmp_path, [row])
    record = dataset.samples[0]
    spans = record["spans_by_type"]["PHONE"]
    assert len(spans) == 2
    value = record["values"]["PHONE_NUM"]
    assert all(record["text"][start:end] == value for start, end in spans)


def test_spy_faker_seed_is_reproducible_and_changes_the_corpus(
    monkeypatch, tmp_path
):
    first = _dataset(monkeypatch, tmp_path, [_VALID], faker_seed=0)
    again = _dataset(monkeypatch, tmp_path, [_VALID], faker_seed=0)
    other = _dataset(monkeypatch, tmp_path, [_VALID], faker_seed=1)
    assert first.samples[0]["text"] == again.samples[0]["text"]
    assert first.samples[0]["text"] != other.samples[0]["text"]
    assert first.faker_seed == 0 and other.faker_seed == 1
    assert first.faker_version


def test_spy_record_values_are_independent_of_read_position(monkeypatch, tmp_path):
    """Values are keyed by source index, so num_samples cannot shift them."""
    rows = [_VALID, _VALID, _VALID]
    full = _dataset(monkeypatch, tmp_path, rows)
    bounded = _dataset(monkeypatch, tmp_path, rows, num_samples=2)
    assert len(bounded) == 2
    assert [record["text"] for record in bounded.samples] == [
        record["text"] for record in full.samples[:2]
    ]
    # Different source indices draw different values.
    assert full.samples[0]["text"] != full.samples[1]["text"]


@pytest.mark.parametrize(
    "row",
    [
        # An I- tag would mis-align: no upstream row has one, so refuse it.
        _row(["<NAME>", " ", "<NAME>"], ["B-NAME", "O", "I-NAME"]),
        # Tag and placeholder disagree.
        _row(["<EMAIL>"], ["B-NAME"]),
        # Unknown PII type.
        _row(["<MADE_UP>"], ["B-MADE_UP"]),
        # Ragged annotations.
        _row(["a ", "<NAME>"], ["O"]),
        # Empty token list.
        _row([], []),
    ],
)
def test_spy_skips_and_counts_malformed_rows(monkeypatch, tmp_path, row):
    dataset = _dataset(monkeypatch, tmp_path, [row])
    assert len(dataset) == 0
    assert dataset.source_record_count == 1
    assert dataset.skipped_record_count == 1
    assert dataset.skipped_reasons == {"malformed": 1}


@pytest.mark.parametrize(
    ("row", "kind"),
    [
        (_row(["nothing ", "private"], ["O", "O"]), "no_pii"),
        (_row(["see ", "<URL>"], ["O", "B-URL"]), "untargeted_only"),
    ],
)
def test_spy_keeps_records_with_nothing_to_rewrite(monkeypatch, tmp_path, row, kind):
    """A URL-only or PII-free consultation is still a document to leave alone."""
    dataset = _dataset(monkeypatch, tmp_path, [row])

    assert len(dataset) == 1
    assert dataset.skipped_record_count == 0
    assert dataset.record_kind_counts[kind] == 1
    sample = dataset[0]
    assert all(label == dataset.copy_token_id for label in sample["labels"])


def test_spy_rejects_an_unknown_subset_without_a_data_file(monkeypatch, tmp_path):
    monkeypatch.setattr(spy, "hf_hub_download", lambda **_: str(tmp_path / "x.jsonl"))
    with pytest.raises(ValueError, match="Unknown SPY subset"):
        spy.SPYEvalDataset(
            args=SimpleNamespace(),
            tokenizer=_regen_tokenizer(),
            dataset_name="fixture/spy",
            revision="fixture-revision",
            subset="poetry",
        )


def test_spy_pins_the_canonical_revision():
    with pytest.raises(ValueError, match="must use revision"):
        spy.SPYEvalDataset(
            args=SimpleNamespace(),
            tokenizer=_regen_tokenizer(),
            revision="not-the-pinned-revision",
        )


def test_every_spy_faker_provider_resolves():
    """A Faker upgrade must fail loudly rather than change the distribution."""
    from faker import Faker

    faker = Faker()
    Faker.seed(0)
    for pii_type, providers in spy.PII_ENT_PROVIDERS.items():
        for provider in providers:
            value = provider(faker)
            assert isinstance(value, str) and value, pii_type


def test_spy_evaluation_tasks_are_pinned():
    tasks = load_task_catalog()
    legal = tasks["spy_legal_questions"]
    medical = tasks["spy_medical_consultations"]
    for task in (legal, medical):
        assert task["_target_"] == "src.edit_regen.data.spy.SPYEvalDataset"
        assert task["dataset_name"] == spy.DATASET_NAME
        assert task["revision"] == spy.PINNED_REVISION
        assert task["faker_seed"] == spy.DEFAULT_FAKER_SEED
    assert legal["subset"] == "legal_questions"
    assert legal["data_file"] == spy.SPY_DATA_FILES["legal_questions"]
    assert medical["subset"] == "medical_consultations"
    assert medical["data_file"] == spy.SPY_DATA_FILES["medical_consultations"]
