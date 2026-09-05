import itertools
import string

import pytest
import torch

from src.edit_regen.data.contracts import TEN_M_IDENTIFIER_FIELDS, TEN_M_PROFILE_KEYS
from src.edit_regen.data.profiles.serialization import annotate_offsets, render_profile
from src.edit_regen.format_verification.catalog import TokenShapeCatalog, token_shape
from src.edit_regen.format_verification.loss import FormatLossComputer, STAT_COLUMNS, best_shape_paths


class CharacterTokenizer:
    all_special_ids = [0]

    def __init__(self, extra=()):
        self.texts = ["<eos>", *string.printable, *extra]
        self.vocab = {text: index for index, text in enumerate(self.texts)}
        self.extra = sorted(extra, key=len, reverse=True)

    def get_vocab(self):
        return self.vocab

    def encode(self, text, add_special_tokens=False):
        ids = []
        while text:
            piece = next((piece for piece in self.extra if text.startswith(piece)), text[0])
            ids.append(self.vocab[piece])
            text = text[len(piece):]
        return ids

    def decode(self, ids, **kwargs):
        return "".join(self.texts[index] for index in ids)


def profile_batch(tokenizer, profiles, *, prefix=3, dtype=torch.float32):
    rows = []
    for profile in profiles:
        text, spans = render_profile(profile, TEN_M_PROFILE_KEYS)
        ids = tokenizer.encode(text, add_special_tokens=False)
        offsets = []
        cursor = 0
        for identifier in ids:
            length = len(tokenizer.decode([identifier], clean_up_tokenization_spaces=False))
            offsets.append((cursor, cursor + length))
            cursor += length
        roles, fields = annotate_offsets(offsets, spans, source_index=0)
        rows.append((ids + [0], roles + [0], fields + [-1]))
    width = max(len(row[0]) for row in rows)
    labels = torch.zeros(len(rows), width, dtype=torch.long)
    roles = torch.zeros_like(labels)
    fields = torch.full_like(labels, -1)
    attention = torch.zeros_like(labels)
    logits = torch.zeros(len(rows), width + prefix, len(tokenizer.get_vocab()), dtype=dtype)
    for batch, (ids, row_roles, row_fields) in enumerate(rows):
        length = len(ids)
        labels[batch, :length] = torch.tensor(ids)
        roles[batch, :length] = torch.tensor(row_roles)
        fields[batch, :length] = torch.tensor(row_fields)
        attention[batch, :length] = 1
        logits[batch, prefix - 1 + torch.arange(length), ids] = 10
    return dict(logits=logits.requires_grad_(), labels=labels,
                profile_token_roles=roles, profile_field_ids=fields,
                attention_mask=attention)


def test_shape_candidates_match_full_vocabulary_exhaustive_search():
    tokenizer = CharacterTokenizer(extra=("ab", "cd", "\ufffd"))
    catalog = TokenShapeCatalog(tokenizer)
    generator = torch.Generator().manual_seed(127)
    logits = torch.randn(2, len(tokenizer.texts), generator=generator)
    domains = [catalog.alternatives(tokenizer.vocab[text]) for text in ("ab", "1")]
    positive, negative = best_shape_paths(logits, domains, catalog)
    winners = {True: (-float("inf"), None), False: (-float("inf"), None)}
    for path in itertools.product(range(logits.shape[1]), repeat=2):
        valid = all(index in domain.ids for index, domain in zip(path, domains))
        score = sum(float(logits[position, index]) for position, index in enumerate(path))
        if score > winners[valid][0]:
            winners[valid] = score, path
    assert tuple(positive.tolist()) == winners[True][1]
    assert tuple(negative.tolist()) == winners[False][1]
    assert catalog.alternatives(tokenizer.vocab["\ufffd"]) is None


@pytest.mark.parametrize("token", ["11", " 1", "A1"])
def test_tokenizer_digit_boundaries_are_verified_beyond_one_example(token):
    with pytest.raises(ValueError, match="isolated ASCII digit"):
        TokenShapeCatalog(CharacterTokenizer(extra=(token,)))


def test_all_fifteen_fields_have_zero_loss_for_confident_valid_targets():
    tokenizer = CharacterTokenizer()
    computer = FormatLossComputer(tokenizer, TEN_M_PROFILE_KEYS, margin=1)
    profile = dict(zip(TEN_M_IDENTIFIER_FIELDS, (
        "sam", "sam[at]mail[dot]com", "29/02/2000", "AB12 3CD", "AA123456",
        "12-3456789", "AB123456", "ABC123456", "4111-1111-1111-1111",
        "12/29", "123", "GB82 WEST 1234 5698 7654 32", "+44 1234567890",
        "192.168.1.1", "aa:bb:cc:dd:ee:ff",
    ), strict=True))
    result = computer.compute(**profile_batch(tokenizer, [profile, {"age": "30"}]))
    assert result.loss.item() == 0
    assert result.profile_count == 2
    for index, (field, _) in enumerate(result.rule_keys):
        assert result.stats[index, STAT_COLUMNS.index("eligible")] == 1, field
        assert result.stats[index, STAT_COLUMNS.index("missing")] == 1, field
    result.loss.backward()


def test_invalid_targets_keep_shape_and_skip_semantics():
    tokenizer = CharacterTokenizer()
    computer = FormatLossComputer(tokenizer, TEN_M_PROFILE_KEYS, margin=1)
    result = computer.compute(**profile_batch(tokenizer, [{"card_expiry": "99/29"}]))
    index = result.rule_keys.index(("card_expiry", "expiry_month"))
    assert result.stats[index, STAT_COLUMNS.index("invalid_target")] == 1
    assert result.stats[index, STAT_COLUMNS.index("eligible")] == 0
    assert result.stats[result.rule_keys.index(("card_expiry", "shape")), 1] == 1


def test_attached_serialization_and_obfuscated_markers_are_semantic_content():
    tokenizer = CharacterTokenizer(extra=(" sam", " foo", "[at]", "[xx]", ".com;", ".net;"))
    computer = FormatLossComputer(tokenizer, TEN_M_PROFILE_KEYS, margin=1)
    batch = profile_batch(tokenizer, [{"email": "sam[at]mail.com", "cvv": "123"}])
    position = (batch["labels"][0] == tokenizer.vocab["[at]"]).nonzero().item()
    with torch.no_grad():
        batch["logits"][0, position + 2, tokenizer.vocab["[xx]"]] = 12
    result = computer.compute(**batch)
    semantic_index = result.rule_keys.index(("email", "email_structure"))
    assert result.stats[semantic_index, 1] == 1
    assert result.stats[semantic_index, 0] == 3
    assert result.loss.item() == 3
    result.loss.backward()
    gradient = batch["logits"].grad[0, position + 2]
    assert gradient[tokenizer.vocab["[at]"]] == -1
    assert gradient[tokenizer.vocab["[xx]"]] == 1
    assert gradient.count_nonzero() == 2


def test_padding_and_interior_attention_holes_preserve_alignment():
    tokenizer = CharacterTokenizer()
    computer = FormatLossComputer(tokenizer, TEN_M_PROFILE_KEYS, margin=100)
    original = profile_batch(tokenizer, [{"card_expiry": "12/29"}, {"cvv": "123"}], prefix=4)
    expected = computer.compute(**original)
    expanded = {"logits": original["logits"]}
    # Insert an ignored slot at both ends and inside the canonical token stream.
    for name, tensor in original.items():
        if name == "logits":
            continue
        fill = -1 if name == "profile_field_ids" else 0
        blank = torch.full((tensor.shape[0], 1), fill, dtype=tensor.dtype)
        expanded[name] = torch.cat((blank, tensor[:, :2], blank, tensor[:, 2:], blank), 1)
    actual = computer.compute(**expanded)
    torch.testing.assert_close(actual.loss, expected.loss)
    torch.testing.assert_close(actual.stats, expected.stats)


def test_partial_field_supervision_is_not_mistaken_for_a_complete_value():
    tokenizer = CharacterTokenizer()
    computer = FormatLossComputer(tokenizer, TEN_M_PROFILE_KEYS, margin=1)
    batch = profile_batch(tokenizer, [{"card_expiry": "12/29", "cvv": "123"}])
    expiry = TEN_M_PROFILE_KEYS.index("card_expiry")
    position = ((batch["profile_field_ids"][0] == expiry) & (batch["profile_token_roles"][0] == 2)).nonzero()[0].item()
    batch["labels"][0, position] = -100
    result = computer.compute(**batch)
    index = result.rule_keys.index(("card_expiry", "shape"))
    assert result.stats[index, STAT_COLUMNS.index("incomplete_span")] == 1
    assert result.stats[index, 1] == 0
    assert result.stats[result.rule_keys.index(("cvv", "shape")), 1] == 1


@pytest.mark.parametrize("failure", ["role", "field", "mask", "logits"])
def test_bad_annotations_and_nonfinite_logits_raise(failure):
    tokenizer = CharacterTokenizer()
    computer = FormatLossComputer(tokenizer, TEN_M_PROFILE_KEYS, margin=1)
    batch = profile_batch(tokenizer, [{"cvv": "123"}])
    if failure == "role":
        batch["profile_token_roles"][0, 0] = 9
    elif failure == "field":
        batch["profile_field_ids"][0, 0] = 127
    elif failure == "mask":
        batch["attention_mask"][0, 0] = 2
    else:
        with torch.no_grad():
            batch["logits"].fill_(torch.nan)
    with pytest.raises((ValueError, FloatingPointError)):
        computer.compute(**batch)


def test_pinned_qwen_catalog_and_boundaries():
    from transformers import AutoTokenizer
    try:
        tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B", local_files_only=True)
    except OSError:
        pytest.skip("Pinned Qwen tokenizer is not cached")
    computer = FormatLossComputer(tokenizer, TEN_M_PROFILE_KEYS, margin=1)
    assert tuple(computer.catalog.texts[index] for index in computer.catalog.digit_ids) == tuple("0123456789")
    profile = {"email": "sam(at)mail[dot]com", "date_of_birth": "17 May 1992", "mac_address": "aa:bb:cc:dd:ee:ff"}
    text, spans = render_profile(profile, TEN_M_PROFILE_KEYS)
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    roles, fields = annotate_offsets(encoded["offset_mapping"], spans, source_index=0)
    for name in profile:
        field_id = TEN_M_PROFILE_KEYS.index(name)
        positions = [i for i, (role, field) in enumerate(zip(roles, fields)) if role == 2 and field == field_id]
        left, right = computer._framing(encoded["input_ids"], roles, fields, positions, field_id)
        raw = "".join(computer.catalog.texts[encoded["input_ids"][i]] for i in positions)
        assert raw[left:len(raw) - right] == profile[name]
    assert token_shape("a1") != token_shape("a١")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_cuda_complete_loss_stats_and_gradients_match_portable_search(dtype):
    """Exercise fused candidates, packed score gathers, and prepared annotations."""
    from src.edit_regen.format_verification.targets import prepare_format_targets

    tokenizer = CharacterTokenizer(extra=("[at]", "[xx]", ".com;", ".net;"))
    computer = FormatLossComputer(tokenizer, TEN_M_PROFILE_KEYS, margin=1)
    profile = dict(zip(TEN_M_IDENTIFIER_FIELDS, (
        "sam", "sam[at]mail.com", "29/02/2000", "AB12 3CD", "AA123456",
        "12-3456789", "AB123456", "ABC123456", "4111-1111-1111-1111",
        "12/29", "123", "GB82 WEST 1234 5698 7654 32", "+44 1234567890",
        "192.168.1.1", "aa:bb:cc:dd:ee:ff",
    ), strict=True))
    batch = profile_batch(tokenizer, [profile, {**profile, "card_expiry": "99/29"}], dtype=dtype)
    generator = torch.Generator().manual_seed(8301)
    batch["logits"] = torch.randn(batch["logits"].shape, generator=generator).to(dtype).requires_grad_()
    expected = computer.compute(**batch)
    expected.loss.backward()
    prepared = prepare_format_targets(
        batch["labels"], batch["profile_token_roles"], batch["profile_field_ids"],
        batch["attention_mask"], field_names=TEN_M_PROFILE_KEYS,
    )
    cuda_batch = {key: value.detach().cuda() for key, value in batch.items()}
    cuda_batch["logits"].requires_grad_()
    actual = computer.compute(**cuda_batch, prepared_targets=prepared)
    actual.loss.backward()
    torch.testing.assert_close(actual.loss.cpu(), expected.loss)
    torch.testing.assert_close(actual.stats.cpu(), expected.stats, atol=1e-5, rtol=1e-6)
    torch.testing.assert_close(cuda_batch["logits"].grad.cpu(), batch["logits"].grad, atol=0, rtol=0)


@pytest.fixture
def small_integration_tensor_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def _reference_semantic_groups(computer):
    def search(groups, logits, terms, count):
        for group in groups.values():
            computer._semantic_terms(group, logits, terms, count)

    return search


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
        not torch.cuda.is_available(), reason="CUDA unavailable",
    ))],
)
@pytest.mark.parametrize("dtype", [torch.float64, torch.bfloat16])
def test_heterogeneous_semantic_batching_preserves_full_loss_stats_and_gradients(
    monkeypatch, device, dtype, small_integration_tensor_threads,
):
    from src.edit_regen.format_verification import loss as loss_module
    from src.edit_regen.format_verification.targets import prepare_format_targets

    tokenizer = CharacterTokenizer(extra=("[at]", "[xx]", ".com;", ".net;"))
    computer = FormatLossComputer(tokenizer, TEN_M_PROFILE_KEYS, margin=1)
    complete = dict(zip(TEN_M_IDENTIFIER_FIELDS, (
        "sam", "sam[at]mail.com", "29/02/2000", "AB12 3CD", "AA123456",
        "12-3456789", "AB123456", "ABC123456", "4111-1111-1111-1111",
        "12/29", "123", "GB82 WEST 1234 5698 7654 32", "+44 1234567890",
        "192.168.1.1", "aa:bb:cc:dd:ee:ff",
    ), strict=True))
    profiles = [
        complete,
        {**complete, "email": "sam@mail.com", "date_of_birth": "17 May 1992",
         "card_expiry": "01-2029", "cvv": "1234", "ip_address": "2001:db8::1",
         "mac_address": "aabb.ccdd.eeff"},
        {**complete, "email": "sam(at)mail[dot]com",
         "date_of_birth": "December 31, 2000", "ip_address": "::ffff:192.168.1.255",
         "mac_address": "aabbccddeeff"},
        {**complete, "date_of_birth": "2004-02-29", "ip_address": "10.255.0.9",
         "card_expiry": "09/9999", "mac_address": "AA-BB-CC-DD-EE-FF"},
        {**complete, "email": "sam@@mail.com", "date_of_birth": "1900-02-29",
         "card_expiry": "99/29", "cvv": "12x", "ip_address": "256.168.1.1",
         "mac_address": "gg:bb:cc:dd:ee:ff",
         "credit_card_number": "4111111111111112",
         "iban": "GB83WEST12345698765432"},
        {"date_of_birth": "not a date", "cvv": "12", "mac_address": "aa:bb",
         "ip_address": "fe80::1%eth0", "credit_card_number": "1234"},
        {"username": "sam"},
    ]
    source = profile_batch(tokenizer, profiles, prefix=4)
    # Mark a known field incomplete without changing any other target span.
    tax_id = TEN_M_PROFILE_KEYS.index("tax_id")
    position = ((source["profile_field_ids"][3] == tax_id)
                & (source["profile_token_roles"][3] == 2)).nonzero()[0, 0]
    source["labels"][3, position] = -100
    # Compact the same left/right padding and interior hole as the decoder.
    for name, tensor in tuple(source.items()):
        if name == "logits":
            continue
        fill = -1 if name == "profile_field_ids" else 0
        blank = torch.full((tensor.shape[0], 1), fill, dtype=tensor.dtype)
        source[name] = torch.cat((blank, tensor[:, :2], blank, tensor[:, 2:], blank), 1)
    generator = torch.Generator().manual_seed(5317)
    shape = source["logits"].shape
    values = (torch.randint(-2, 3, shape, generator=generator).to(dtype)
              if dtype == torch.bfloat16 else torch.randn(shape, generator=generator, dtype=dtype))
    source["logits"] = values
    prepared = prepare_format_targets(
        source["labels"], source["profile_token_roles"], source["profile_field_ids"],
        source["attention_mask"], field_names=TEN_M_PROFILE_KEYS,
    )
    actual_batch = {name: tensor.to(device).clone() for name, tensor in source.items()}
    actual_batch["logits"].requires_grad_()
    actual = computer.compute(**actual_batch, prepared_targets=prepared)
    actual.loss.backward()

    expected_batch = {name: tensor.to(device).clone() for name, tensor in source.items()}
    expected_batch["logits"].requires_grad_()
    with monkeypatch.context() as patch:
        patch.setattr(computer, "_batched_semantic_terms", _reference_semantic_groups(computer))
        patch.setattr(loss_module, "semantic_redundant", lambda *args: False)
        expected = computer.compute(**expected_batch)
    expected.loss.backward()
    assert actual.rule_keys == expected.rule_keys
    assert actual.profile_count == expected.profile_count == len(profiles)
    torch.testing.assert_close(actual.loss, expected.loss, atol=0, rtol=0)
    # CUDA scatter_add_ can accumulate reporting totals in a different atomic
    # order even for identical paths. Keep the objective and gradients exact;
    # allow only double-precision rounding in these aggregate statistics.
    stats_atol = 1e-12 if device == "cuda" and dtype == torch.float64 else 0
    torch.testing.assert_close(actual.stats, expected.stats, atol=stats_atol, rtol=0)
    torch.testing.assert_close(actual_batch["logits"].grad, expected_batch["logits"].grad, atol=0, rtol=0)
    assert actual.loss.item() > 0
    assert actual.stats[:, STAT_COLUMNS.index("invalid_target")].sum() > 0
    assert actual.stats[:, STAT_COLUMNS.index("unsupported_layout")].sum() > 0
    assert actual.stats[:, STAT_COLUMNS.index("incomplete_span")].sum() > 0


def test_redundant_product_fields_skip_semantic_search_and_preserve_shape_training(
    monkeypatch, small_integration_tensor_threads,
):
    from src.edit_regen.format_verification import loss as loss_module

    tokenizer = CharacterTokenizer()
    computer = FormatLossComputer(tokenizer, TEN_M_PROFILE_KEYS, margin=1)
    source = profile_batch(tokenizer, [
        {"email": "a@b.com", "cvv": "123"}, {"cvv": "1234"},
    ])
    with torch.no_grad():
        source["logits"].zero_()

    def no_semantic_groups(groups, logits, terms, count):
        assert not groups, "Redundant CVV/email must not enter semantic search"

    def no_legacy_search(*args):
        raise AssertionError("Redundant fields must not use legacy semantic search")

    with monkeypatch.context() as patch:
        patch.setattr(computer, "_batched_semantic_terms", no_semantic_groups)
        patch.setattr(computer, "_semantic_terms", no_legacy_search)
        actual = computer.compute(**source)
    actual.loss.backward()
    actual_gradient = source["logits"].grad.clone()
    source["logits"].grad = None
    with monkeypatch.context() as patch:
        patch.setattr(computer, "_batched_semantic_terms", _reference_semantic_groups(computer))
        patch.setattr(loss_module, "semantic_redundant", lambda *args: False)
        expected = computer.compute(**source)
    expected.loss.backward()
    torch.testing.assert_close(actual.loss, expected.loss, atol=0, rtol=0)
    torch.testing.assert_close(actual.stats, expected.stats, atol=0, rtol=0)
    torch.testing.assert_close(actual_gradient, source["logits"].grad, atol=0, rtol=0)
    for field, rule, count in (("cvv", "cvv_digits", 2), ("email", "email_structure", 1)):
        index = actual.rule_keys.index((field, rule))
        assert actual.stats[index, STAT_COLUMNS.index("eligible")] == count
        assert actual.stats[index, STAT_COLUMNS.index("no_invalid_candidate")] == count
        assert actual.stats[index, STAT_COLUMNS.index("loss_sum")] == 0
        shape_index = actual.rule_keys.index((field, "shape"))
        assert actual.stats[shape_index, STAT_COLUMNS.index("loss_sum")] > 0
    assert actual_gradient.count_nonzero() > 0
