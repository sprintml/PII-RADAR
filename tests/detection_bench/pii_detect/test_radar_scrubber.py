"""The PII-RADAR wrapper, exercised without loading the export.

The pure helpers (threshold mapping, model-directory resolution, piece cutting, span recovery) are tested directly;
the scrubber is built through a patched ``__init__`` around a fake tokenizer and a fake ``regenerate``, the same
pattern ``test_anonymizer.py`` uses. The fake model flags every capitalised word: radar mode rewrites it to ``X``,
redact mode masks it.
"""

from __future__ import annotations

import json
import re
from types import SimpleNamespace

import pytest
import torch

from src.detection_bench.common.paths import REPO_ROOT
from src.detection_bench.pii_detect.base import PIIDetection
from src.detection_bench.pii_detect.radar import (
    COPY_PROBABILITIES_COLUMN,
    DEFAULT_MODEL_DIR_BY_MODE,
    MODEL_DIR_ENV,
    PROFILES_COLUMN,
    RADAR_MODE,
    RADAR_MODES,
    REDACT_MODE,
    REDACT_PLACEHOLDER,
    REPLACEMENTS_COLUMN,
    RadarScrubber,
    contiguous_spans,
    copy_threshold,
    export_lineage,
    gate_column,
    locate_export,
    piece_bounds,
    pool_profile_keys,
    redact_detections,
    resolve_model_dir,
    sparse_gate,
)
from src.detection_bench.pii_detect.registry import get_spec

WORD_RE = re.compile(r"\S+")
EDITED_COPY_PROBABILITY = 0.2
COPIED_COPY_PROBABILITY = 0.9


class FakeTokenizer:
    """Whitespace tokenizer: one token per non-blank run, ids index a growing vocabulary."""

    def __init__(self) -> None:
        self.vocab: list[str] = []

    def _id(self, word: str) -> int:
        if word not in self.vocab:
            self.vocab.append(word)
        return self.vocab.index(word)

    def __call__(self, text: str, add_special_tokens: bool = False, return_offsets_mapping: bool = False) -> dict:
        matches = list(WORD_RE.finditer(text))
        encoded = {"input_ids": [self._id(m.group()) for m in matches]}
        if return_offsets_mapping:
            encoded["offset_mapping"] = [(m.start(), m.end()) for m in matches]
        return encoded

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return " ".join(self.vocab[i] for i in ids)


def _pad_rows(rows: list[list], fill) -> torch.Tensor:
    width = max(len(row) for row in rows)
    return torch.tensor([row + [fill] * (width - len(row)) for row in rows])


class FakeModel:
    """Gates every word starting with a capital letter (rewritten to ``X``); records the calls it received.

    The result mirrors ``RadarOutput``: right-padded ``copy_mask`` / ``copy_probabilities`` / ``attention_mask``
    over the words plus one copied EOS position, and ``texts`` / ``edits`` for the rewrite. ``profile`` stands in
    for the text-conditioned export, which spells out the identity it sampled; left None the model hands back
    ``profile_texts=None``, as the DDIM prior does. ``conditioned`` sets the ablation exports' ``profile_conditioned``
    flag (left None, the config lacks it, as older exports' do); an unconditioned model refuses sampled profiles.
    """

    def __init__(self, tokenizer: FakeTokenizer, profile: str | None = None, conditioned: bool | None = None) -> None:
        self.tokenizer = tokenizer
        self.profile = profile
        self.calls: list[dict] = []
        self.config = SimpleNamespace(copy_thr=0.5)
        if conditioned is not None:
            self.config.profile_conditioned = conditioned

    def _regenerate_one(self, document: str) -> tuple[str, list[tuple[object, object]], list[bool]]:
        doc_edits: list[tuple[object, object]] = []
        copied: list[bool] = []

        def _edit(match: re.Match[str]) -> str:
            word = match.group()
            if not word[:1].isupper():
                copied.append(True)
                return word
            copied.append(False)
            # Edits are (source ids, replacement ids); the real model hands back tensors for both.
            doc_edits.append((torch.tensor([self.tokenizer._id(word)]), [self.tokenizer._id("X")]))
            return "X"

        # Whitespace survives untouched, as it does in the real decode of copied tokens.
        return WORD_RE.sub(_edit, document), doc_edits, copied

    def regenerate(self, documents, profiles, *, sample_profiles, copy_thr, generator):
        if sample_profiles and not getattr(self.config, "profile_conditioned", True):
            raise ValueError("this PII-RADAR is unconditioned: it reads the document alone and takes no profile")
        self.calls.append({"documents": list(documents), "sample_profiles": sample_profiles, "copy_thr": copy_thr})
        results = [self._regenerate_one(document) for document in documents]
        copy_rows = [copied + [True] for _, _, copied in results]
        return SimpleNamespace(
            texts=[text for text, _, _ in results],
            edits=[edits for _, edits, _ in results],
            copy_mask=_pad_rows(copy_rows, False),
            copy_probabilities=_pad_rows(
                [[COPIED_COPY_PROBABILITY if flag else EDITED_COPY_PROBABILITY for flag in row] for row in copy_rows],
                0.0,
            ),
            attention_mask=_pad_rows([[1] * len(row) for row in copy_rows], 0),
            profile_texts=None if self.profile is None else [self.profile] * len(results),
        )


@pytest.fixture
def make_scrubber(monkeypatch):
    def _make(
        mode: str = RADAR_MODE, profile: str | None = None, conditioned: bool | None = None
    ) -> tuple[RadarScrubber, FakeModel]:
        tokenizer = FakeTokenizer()
        model = FakeModel(tokenizer, profile, conditioned)

        def _fake_init(
            self, model_dir=None, *, device=None, score_threshold=None, seed=0, max_document_tokens=4, mode=mode
        ):
            self.mode = mode
            self._model_dir = "/exports/PII-RADAR"
            self._device = "cpu"
            self._copy_thr = copy_threshold(score_threshold)
            self._seed = seed
            self._max_document_tokens = max_document_tokens
            self._profile_filter = None
            self._profile_pool_root = None
            self._quantization = None
            self._packed = False
            self._generator = None
            self._model = model
            self._checkpoint = None
            self._tokenizer = tokenizer

        monkeypatch.setattr(RadarScrubber, "__init__", _fake_init)
        return RadarScrubber(), model

    return _make


@pytest.fixture
def scrubber(make_scrubber) -> tuple[RadarScrubber, FakeModel]:
    return make_scrubber(RADAR_MODE)


@pytest.fixture
def redactor(make_scrubber) -> tuple[RadarScrubber, FakeModel]:
    return make_scrubber(REDACT_MODE)


# --- helpers ---------------------------------------------------------------------------------------------


def test_copy_threshold_is_the_complement_of_the_edit_confidence() -> None:
    assert copy_threshold(None) is None
    assert copy_threshold(0.3) == pytest.approx(0.7)
    assert copy_threshold(0.5) == pytest.approx(0.5)
    with pytest.raises(ValueError, match="score_threshold"):
        copy_threshold(1.5)


def test_resolve_model_dir_explicit_then_env_then_the_mode_default(monkeypatch) -> None:
    monkeypatch.delenv(MODEL_DIR_ENV, raising=False)
    assert resolve_model_dir(None) == DEFAULT_MODEL_DIR_BY_MODE[RADAR_MODE]
    assert resolve_model_dir(None, mode=REDACT_MODE) == DEFAULT_MODEL_DIR_BY_MODE[REDACT_MODE]
    # Both defaults are exports of this repository: the default revision's directory and the gate-only one.
    assert DEFAULT_MODEL_DIR_BY_MODE[RADAR_MODE] == str(REPO_ROOT / "outputs" / "hub" / "PII-RADAR")
    assert DEFAULT_MODEL_DIR_BY_MODE[REDACT_MODE] == str(REPO_ROOT / "outputs" / "hub" / "PII-RADAR-detection")
    monkeypatch.setenv(MODEL_DIR_ENV, "/env/PII-RADAR")
    assert resolve_model_dir(None) == "/env/PII-RADAR"
    assert resolve_model_dir(None, mode=REDACT_MODE) == "/env/PII-RADAR"
    assert resolve_model_dir("/explicit") == "/explicit"
    with pytest.raises(ValueError, match="mode must be one of"):
        resolve_model_dir(None, mode="mask")


def test_locate_export_resolves_relative_spellings_under_the_repository_root(tmp_path) -> None:
    (tmp_path / "outputs" / "hub" / "PII-RADAR-detection").mkdir(parents=True)
    root = str(tmp_path)
    expected = str(tmp_path / "outputs" / "hub" / "PII-RADAR-detection")
    # The demo's spelling, relative to the repository root, and the short `hub/...` one under `outputs/hub`.
    assert locate_export("outputs/hub/PII-RADAR-detection", root) == expected
    assert locate_export("hub/PII-RADAR-detection", root) == expected
    # Unknown relative paths and absolute paths are handed back untouched for the loader to complain about.
    assert locate_export("hub/Missing", root) == "hub/Missing"
    assert locate_export("/abs/PII-RADAR", root) == "/abs/PII-RADAR"
    # A relative directory that exists where the process runs wins over the repository root.
    assert locate_export(".", root) == "."


def test_locate_export_resolves_a_registered_revision_to_its_export_directory(tmp_path) -> None:
    # The registry names the directory whether or not it was exported yet; the loader complains if it was not.
    root = str(tmp_path)
    assert locate_export("main", root) == str(tmp_path / "outputs" / "hub" / "PII-RADAR")
    assert locate_export("pii_radar", root) == str(tmp_path / "outputs" / "hub" / "PII-RADAR-pii_radar")
    assert locate_export("radar_ckpts") == str(REPO_ROOT / "outputs" / "hub" / "PII-RADAR-radar_ckpts")
    # A name the registry does not know is no revision.
    assert locate_export("not_a_revision", root) == "not_a_revision"


def test_export_lineage_reads_the_source_checkpoint_from_the_export_config(tmp_path) -> None:
    export = tmp_path / "PII-RADAR"
    export.mkdir()
    # No config at all: the directory name is all there is.
    assert export_lineage(str(export)) == "PII-RADAR"
    (export / "config.json").write_text(json.dumps({"copy_thr": 0.5}))
    assert export_lineage(str(export) + "/") == "PII-RADAR"
    (export / "config.json").write_text(
        json.dumps(
            {
                "source_checkpoints": {
                    "radar_checkpoint": "/repo/outputs/radar/radar_ignore/model.pth",
                    "radar_sha256": "327bee776ca9b24013e396ff0db0083723d224b49f48d1337357de1e5fc4b952",
                }
            }
        )
    )
    assert export_lineage(str(export)) == "radar_ignore-327bee77"


def _write_multi_checkpoint_export(export) -> None:
    """The config layout `radar_ckpts` ships: per-checkpoint sources, the last checkpoint the default."""
    runs = "/repo/outputs/radar/new_ip_radar_ckpt"
    export.mkdir()
    (export / "config.json").write_text(
        json.dumps(
            {
                "checkpoints": ["checkpoint-781", "checkpoint-7029", "checkpoint-20086"],
                "default_checkpoint": "checkpoint-20086",
                "source_checkpoints": {
                    "checkpoints": {
                        name: {"radar_checkpoint": f"{runs}/{name}/model.pth", "radar_sha256": digest}
                        for name, digest in (
                            ("checkpoint-781", "aa11" * 16),
                            ("checkpoint-7029", "5f25c48d" + "0" * 56),
                            ("checkpoint-20086", "ff22" * 16),
                        )
                    },
                    "revision": "radar_ckpts",
                },
            }
        )
    )


def test_export_lineage_names_the_checkpoint_of_a_multi_checkpoint_export(tmp_path) -> None:
    export = tmp_path / "PII-RADAR-radar_ckpts"
    _write_multi_checkpoint_export(export)
    assert export_lineage(str(export), "checkpoint-7029") == "new_ip_radar_ckpt@checkpoint-7029-5f25c48d"
    assert export_lineage(str(export), "checkpoint-781") == "new_ip_radar_ckpt@checkpoint-781-aa11aa11"
    # Without a name the export's own default is what loads, and what the key names.
    assert export_lineage(str(export)) == "new_ip_radar_ckpt@checkpoint-20086-ff22ff22"


def test_piece_bounds_keeps_a_short_text_whole() -> None:
    text = "a bb ccc"
    starts = [0, 2, 5]
    assert piece_bounds(text, starts, max_tokens=3) == [(0, 8)]
    with pytest.raises(ValueError, match="max_tokens"):
        piece_bounds(text, starts, max_tokens=0)


def test_piece_bounds_tile_the_text_and_cut_on_whitespace() -> None:
    text = "one two three four five six seven"
    starts = [m.start() for m in WORD_RE.finditer(text)]
    bounds = piece_bounds(text, starts, max_tokens=3)
    pieces = [text[a:b] for a, b in bounds]
    assert "".join(pieces) == text
    # Each cut lands right after a space, so no word is split.
    assert pieces == ["one two three ", "four five six ", "seven"]


def test_piece_bounds_fall_back_to_the_token_cut_without_nearby_whitespace() -> None:
    text = "abcdefghij" * 4
    # Pretend every two characters are one token: no whitespace anywhere within the lookback.
    starts = list(range(0, len(text), 2))
    bounds = piece_bounds(text, starts, max_tokens=5, lookback=3)
    assert bounds == [(0, 10), (10, 20), (20, 30), (30, 40)]
    assert "".join(text[a:b] for a, b in bounds) == text


def test_contiguous_spans_are_half_open_runs() -> None:
    assert contiguous_spans([]) == []
    assert contiguous_spans([False, True, True, False, True]) == [(1, 3), (4, 5)]
    assert contiguous_spans([True]) == [(0, 1)]


def test_redact_detections_trim_the_leading_space_and_merge_a_token_run() -> None:
    text = "call Ann Lee now"
    # Qwen-style offsets: the space before a word belongs to its token.
    offsets = [(0, 4), (4, 8), (8, 12), (12, 16)]
    edited = [False, True, True, False]
    probabilities = [0.9, 0.3, 0.1, 0.8]
    detections = redact_detections(text, offsets, edited, probabilities, detector_name="radar")
    assert detections == [PIIDetection("PII", "Ann Lee", 5, 12, pytest.approx(0.9), "radar")]
    # A flagged run of pure whitespace has nothing to mask.
    assert redact_detections("a  b", [(0, 1), (1, 2), (2, 4)], [False, True, False], [1, 0, 1], detector_name="r") == []
    with pytest.raises(ValueError, match="gate flags"):
        redact_detections(text, offsets, edited[:2], probabilities, detector_name="radar")


def test_sparse_gate_keeps_the_uncertain_tokens_in_document_coordinates() -> None:
    offsets = [(0, 4), (4, 8), (8, 12)]
    probabilities = [0.99995, 0.31234567, 0.99842]
    # The first token is copied at every threshold up to the ceiling and is left out; the rest are shifted and rounded.
    assert sparse_gate(offsets, probabilities, piece_start=100) == [[104, 108, 0.3123], [108, 112, 0.9984]]
    assert sparse_gate(offsets, probabilities, ceiling=0.5) == [[4, 8, 0.3123]]
    assert sparse_gate([], []) == []
    with pytest.raises(ValueError, match="copy probabilities"):
        sparse_gate(offsets, probabilities[:2])
    assert gate_column([[[4, 8, 0.3123]], []]) == ["[[4, 8, 0.3123]]", "[]"]


# --- scrubber -------------------------------------------------------------------------------------------


def test_registry_spec_declares_device_threshold_modes_and_model_dir() -> None:
    spec = get_spec("radar")
    assert spec.module == "radar" and spec.class_name == "RadarScrubber"
    assert spec.gpu and spec.score_threshold and spec.model_dir and spec.checkpoint and not spec.batch_size
    assert spec.modes == RADAR_MODES == (RADAR_MODE, REDACT_MODE)
    assert spec.quantization


def test_unknown_mode_is_refused_before_the_export_is_touched() -> None:
    with pytest.raises(ValueError, match="mode must be one of"):
        RadarScrubber(mode="mask")


def test_unknown_quantization_is_refused_before_the_export_is_touched() -> None:
    with pytest.raises(ValueError, match="quantization must be one of"):
        RadarScrubber(quantization="int3")


def test_cache_key_names_the_quantization(scrubber) -> None:
    # A quantized decoder gates a few tokens per 10k differently, so its outputs must never share a key with bf16.
    radar, _ = scrubber
    plain = radar.cache_key
    radar._quantization = "int8"
    assert radar.cache_key == f"{plain}:quant=int8"


def test_cache_key_names_packed_batches(scrubber) -> None:
    # Packing moves a few gate scores, so its outputs must never share a key with the padded path.
    radar, _ = scrubber
    plain = radar.cache_key
    radar._packed = True
    assert radar.cache_key == f"{plain}:packed"


def test_blank_inputs_pass_through_with_an_empty_ledger(scrubber) -> None:
    detector, model = scrubber
    texts, columns = detector.scrub_batch_detailed(["", "   ", None])
    assert texts == ["", "   ", ""]
    assert columns == {REPLACEMENTS_COLUMN: ["[]", "[]", "[]"], COPY_PROBABILITIES_COLUMN: ["[]", "[]", "[]"]}
    assert model.calls == []


def test_rewrite_and_ledger_from_edits(scrubber) -> None:
    detector, model = scrubber
    texts, columns = detector.scrub_batch_detailed(["call Ann now", "no pii"])
    assert texts == ["call X now", "no pii"]
    ledgers = [json.loads(cell) for cell in columns[REPLACEMENTS_COLUMN]]
    assert ledgers == [[{"original": "Ann", "replacement": "X"}], []]
    assert model.calls[0]["sample_profiles"] is True and model.calls[0]["copy_thr"] is None
    assert detector.scrub_batch(["call Ann now"]) == ["call X now"]


def test_sampled_profile_texts_are_recorded_once_per_piece(make_scrubber) -> None:
    profile = "given_name:Mark; last_name:Twain"
    detector, _ = make_scrubber(RADAR_MODE, profile)
    long_text = "Ann met Bob and Cid then Dee left"  # two pieces under the cap of four tokens
    texts, columns = detector.scrub_batch_detailed([long_text, "no pii", ""])
    assert texts == ["X met X and X then X left", "no pii", ""]
    assert [json.loads(cell) for cell in columns[PROFILES_COLUMN]] == [[profile, profile], [profile], []]


def test_a_prior_without_profile_texts_writes_no_profile_column(scrubber) -> None:
    detector, _ = scrubber
    _, columns = detector.scrub_batch_detailed(["call Ann now"])
    assert PROFILES_COLUMN not in columns


def test_exports_without_the_flag_are_profile_conditioned(scrubber, make_scrubber) -> None:
    detector, _ = scrubber
    assert detector.profile_conditioned
    assert make_scrubber(RADAR_MODE, conditioned=True)[0].profile_conditioned


def test_an_unconditioned_export_reads_the_document_alone(make_scrubber) -> None:
    # The `abl_unconditioned` export decodes an empty profile per piece and refuses sample_profiles=True.
    detector, model = make_scrubber(RADAR_MODE, "", conditioned=False)
    assert not detector.profile_conditioned
    texts, columns = detector.scrub_batch_detailed(["call Ann now", "no pii", ""])
    assert texts == ["call X now", "no pii", ""]
    assert model.calls[0]["sample_profiles"] is False
    # Gate and ledger as for every radar export, but no profile column of empty strings.
    assert set(columns) == {REPLACEMENTS_COLUMN, COPY_PROBABILITIES_COLUMN}
    assert json.loads(columns[REPLACEMENTS_COLUMN][0]) == [{"original": "Ann", "replacement": "X"}]


def test_a_profile_filter_on_an_unconditioned_export_is_refused(make_scrubber) -> None:
    detector, _ = make_scrubber(RADAR_MODE, "", conditioned=False)
    with pytest.raises(ValueError, match="is unconditioned"):
        detector._restrict_profile_pool("english_plain_email")


# --- profile pool -----------------------------------------------------------------------------------------

V1_FIELDS = ("region", "given_name", "email")
BENCHMAXX_FIELDS = (*V1_FIELDS, "username", "url")


class ProfilePool:
    """Stands in for the export module's ``ProfilePool``, which ``_use_profile_pool`` reads off the model's module.

    ``FakeModel`` is defined here, so this module is the one the scrubber looks the class up in.
    """

    def __init__(self, root: str, subsets, splits, eos_token_id: int) -> None:
        self.args = (root, tuple(subsets), tuple(splits), eos_token_id)

    def __len__(self) -> int:
        return 3


def _write_pool(root, keys: tuple[str, ...]):
    root.mkdir(parents=True)
    (root / "manifest.json").write_text(json.dumps({"profile_keys": list(keys)}))
    return root


def _pool_config(model: FakeModel, export_pool, fields: tuple[str, ...] = BENCHMAXX_FIELDS) -> None:
    model.config.profile_fields = list(fields)
    model.config.profile_pool_path = str(export_pool)
    model.config.profile_pool_subsets = ["profiles", "mockaroo_profiles"]
    model.config.profile_pool_splits = ["train", "validation"]
    model.config.profile_separator_id = 7


def test_pool_profile_keys_reads_the_root_manifest(tmp_path) -> None:
    assert pool_profile_keys(str(_write_pool(tmp_path / "pool", V1_FIELDS))) == V1_FIELDS
    assert pool_profile_keys(str(tmp_path / "missing")) is None


def test_a_profile_pool_stating_the_export_fields_replaces_the_sampled_pool(tmp_path, make_scrubber) -> None:
    detector, model = make_scrubber(RADAR_MODE, "region:US")
    _pool_config(model, _write_pool(tmp_path / "v1_pool", V1_FIELDS))
    pool = _write_pool(tmp_path / "benchmaxx_pool", BENCHMAXX_FIELDS)
    detector._profile_pool_root = str(pool)
    detector._use_profile_pool(str(pool))
    assert isinstance(model._profile_pool, ProfilePool)
    assert model._profile_pool.args == (str(pool), ("profiles", "mockaroo_profiles"), ("train", "validation"), 7)
    assert detector._pool_root == str(pool)
    assert detector.cache_key == "radar:PII-RADAR:copy_thr=0.5:seed=0:pool=benchmaxx_pool"


def test_a_profile_pool_over_other_fields_is_refused(tmp_path, make_scrubber) -> None:
    detector, model = make_scrubber(RADAR_MODE, "region:US")
    _pool_config(model, tmp_path / "unused")
    pool = _write_pool(tmp_path / "v1_pool", V1_FIELDS)
    with pytest.raises(ValueError, match="was trained on profile_fields"):
        detector._use_profile_pool(str(pool))
    assert not hasattr(model, "_profile_pool")


def test_a_profile_pool_on_an_unconditioned_export_is_refused(tmp_path, make_scrubber) -> None:
    detector, model = make_scrubber(RADAR_MODE, "", conditioned=False)
    _pool_config(model, tmp_path / "unused")
    with pytest.raises(ValueError, match="needs a profile-conditioned export"):
        detector._use_profile_pool(str(_write_pool(tmp_path / "pool", BENCHMAXX_FIELDS)))


def test_an_export_pool_missing_profile_fields_is_warned_about(tmp_path, make_scrubber, caplog) -> None:
    detector, model = make_scrubber(RADAR_MODE, "region:US")
    _pool_config(model, _write_pool(tmp_path / "v1_pool", V1_FIELDS))
    with caplog.at_level("WARNING", logger="src.detection_bench.pii_detect.radar"):
        detector._warn_on_pool_fields()
    assert "states 3 of its 5 profile fields (missing username, url)" in caplog.text
    caplog.clear()
    model.config.profile_fields = list(V1_FIELDS)
    with caplog.at_level("WARNING", logger="src.detection_bench.pii_detect.radar"):
        detector._warn_on_pool_fields()
    assert caplog.text == ""


def test_the_radar_spec_takes_a_profile_pool() -> None:
    assert get_spec("radar").profile_pool


def test_long_documents_are_cut_regenerated_in_pieces_and_reassembled(scrubber) -> None:
    detector, model = scrubber
    long_text = "Ann met Bob and Cid then Dee left"  # eight tokens, cap of four per piece
    texts, columns = detector.scrub_batch_detailed([long_text, "short"])
    assert texts == ["X met X and X then X left", "short"]
    assert [d["original"] for d in json.loads(columns[REPLACEMENTS_COLUMN][0])] == ["Ann", "Bob", "Cid", "Dee"]
    # Both pieces of the long document and the short one went through one regenerate call, in order.
    assert model.calls[0]["documents"] == ["Ann met Bob and ", "Cid then Dee left", "short"]


def test_the_gate_is_recorded_per_token_in_document_coordinates(scrubber) -> None:
    detector, _ = scrubber
    long_text = "Ann met Bob and Cid then Dee left"  # cut after "and " (16 chars) under the cap of four tokens
    _, columns = detector.scrub_batch_detailed([long_text, "no pii", ""])
    gates = [json.loads(cell) for cell in columns[COPY_PROBABILITIES_COLUMN]]
    # Every fake token sits under the ceiling; the second piece's offsets are shifted by the first piece's length.
    assert gates[0] == [
        [0, 3, EDITED_COPY_PROBABILITY],
        [4, 7, COPIED_COPY_PROBABILITY],
        [8, 11, EDITED_COPY_PROBABILITY],
        [12, 15, COPIED_COPY_PROBABILITY],
        [16, 19, EDITED_COPY_PROBABILITY],
        [20, 24, COPIED_COPY_PROBABILITY],
        [25, 28, EDITED_COPY_PROBABILITY],
        [29, 33, COPIED_COPY_PROBABILITY],
    ]
    assert [long_text[start:end] for start, end, _ in gates[0]] == long_text.split()
    assert gates[1] == [[0, 2, COPIED_COPY_PROBABILITY], [3, 6, COPIED_COPY_PROBABILITY]]
    assert gates[2] == []


def test_threshold_and_cache_key(monkeypatch, scrubber) -> None:
    detector, _ = scrubber
    detector._copy_thr = copy_threshold(0.3)
    detector.scrub_batch(["x Ann"])
    assert detector._model.calls[-1]["copy_thr"] == pytest.approx(0.7)
    assert detector.cache_key == "radar:PII-RADAR:copy_thr=0.7:seed=0"
    detector._copy_thr = None
    assert detector.cache_key == "radar:PII-RADAR:copy_thr=0.5:seed=0"


def test_cache_key_names_the_loaded_checkpoint(tmp_path, scrubber) -> None:
    detector, _ = scrubber
    export = tmp_path / "PII-RADAR-radar_ckpts"
    _write_multi_checkpoint_export(export)
    detector._model_dir = str(export)
    detector._checkpoint = "checkpoint-7029"
    assert detector.cache_key == "radar:new_ip_radar_ckpt@checkpoint-7029-5f25c48d:copy_thr=0.5:seed=0"
    detector._checkpoint = "checkpoint-781"
    assert detector.cache_key == "radar:new_ip_radar_ckpt@checkpoint-781-aa11aa11:copy_thr=0.5:seed=0"


def test_miscounted_model_output_is_refused(scrubber) -> None:
    detector, model = scrubber
    model.regenerate = lambda documents, profiles, **kwargs: SimpleNamespace(texts=["only one"], edits=[[]])
    with pytest.raises(ValueError, match="radar.regenerate returned 1 result groups for 2 pieces"):
        detector.scrub_batch(["a Ann", "b Bob"])


# --- redact mode ------------------------------------------------------------------------------------------


def test_redact_masks_the_gated_spans_and_writes_no_ledger(redactor) -> None:
    detector, model = redactor
    assert detector.mode == REDACT_MODE and detector.name == "radar"
    texts, columns = detector.scrub_batch_detailed(["call Ann Lee now", "no pii", "", None])
    # Adjacent gated tokens are one span, one placeholder; the whitespace around it is kept.
    assert texts == [f"call {REDACT_PLACEHOLDER} now", "no pii", "", ""]
    assert REDACT_PLACEHOLDER == "[MASKED_PII]"
    # No ledger, but the gate is recorded here too, so redact outputs can be re-thresholded like radar ones.
    assert set(columns) == {COPY_PROBABILITIES_COLUMN}
    assert json.loads(columns[COPY_PROBABILITIES_COLUMN][0]) == [
        [0, 4, COPIED_COPY_PROBABILITY],
        [5, 8, EDITED_COPY_PROBABILITY],
        [9, 12, EDITED_COPY_PROBABILITY],
        [13, 16, COPIED_COPY_PROBABILITY],
    ]
    assert columns[COPY_PROBABILITIES_COLUMN][2:] == ["[]", "[]"]
    assert model.calls[0]["sample_profiles"] is True and model.calls[0]["copy_thr"] is None
    # The model's own rewrite (`X`) never reaches the output.
    assert detector.scrub_batch(["Ann"]) == [REDACT_PLACEHOLDER]


def test_redact_reassembles_long_documents_from_their_pieces(redactor) -> None:
    detector, model = redactor
    long_text = "Ann met Bob and Cid then Dee left"
    texts, _ = detector.scrub_batch_detailed([long_text, "short"])
    p = REDACT_PLACEHOLDER
    assert texts == [f"{p} met {p} and {p} then {p} left", "short"]
    assert model.calls[0]["documents"] == ["Ann met Bob and ", "Cid then Dee left", "short"]


def test_redact_cache_key_carries_the_mode_tag(redactor) -> None:
    detector, _ = redactor
    assert detector.cache_key == "radar_redact:PII-RADAR:copy_thr=0.5:seed=0"
    detector._copy_thr = copy_threshold(0.3)
    assert detector.cache_key == "radar_redact:PII-RADAR:copy_thr=0.7:seed=0"


def test_redact_refuses_a_gate_row_that_does_not_match_the_piece_tokens(redactor) -> None:
    detector, model = redactor
    real = model.regenerate

    def _one_position_short(documents, profiles, **kwargs):
        result = real(documents, profiles, **kwargs)
        result.attention_mask = result.attention_mask[:, :-1]
        return result

    model.regenerate = _one_position_short
    with pytest.raises(ValueError, match=r"radar.copy_mask returned 2 gated positions for 3 tokens"):
        detector.scrub_batch(["a Ann"])
