"""The prompted-LLM scrubbers' pure parts and the Blablador client, without a model or the network.

Answers are canned strings; the HTTP client runs against `httpx.MockTransport` with a no-op sleep.
"""

from __future__ import annotations

import json

import httpx
import pytest

from src.detection_bench.pii_detect.blablador import (
    ApiFailure,
    BlabladorAuthError,
    BlabladorClient,
    BlabladorError,
    Completion,
    QwenBlabladorScrubber,
    QwenGenericBlabladorScrubber,
    RateLimiter,
    ShinraiScrubber,
)
from src.detection_bench.pii_detect.prompted_llm import (
    ENTITIES_COLUMN,
    ENTITIES_SCHEMA_JSON,
    ENTITY_TYPES,
    GENERIC_ENTITIES_SCHEMA_JSON,
    GENERIC_SYSTEM_PROMPT,
    PACK_SEPARATOR,
    REPLACEMENTS_COLUMN,
    SHINRAI_PACK_CHARS,
    SPANS_COLUMN,
    STATUS_COLUMN,
    UNKNOWN_LABEL,
    Entity,
    LlmStatus,
    align_replacements,
    apply_surrogates,
    find_occurrences,
    mask_entities,
    pack_documents,
    parse_entities,
    parse_shinrai,
    resolve_completion,
    split_shinrai_pack,
)

DOC = "Dear Ana Lopez, your card 4111 1111 1111 1111 is linked to ana@example.com. Ana Lopez, Annual review."
ANSWER = json.dumps(
    {
        "entities": [
            {"text": "Ana Lopez", "type": "NAME", "replacement": "Maria Ruiz"},
            {"text": "4111 1111 1111 1111", "type": "CREDIT_CARD", "replacement": "4000 1234 5678 9010"},
            {"text": "ana@example.com", "type": "EMAIL", "replacement": "maria@example.org"},
        ]
    }
)
MASKED_DOC = (
    "Dear [MASKED_PERSON], your card [MASKED_CREDIT_CARD] is linked to [MASKED_EMAIL_ADDRESS]. "
    "[MASKED_PERSON], Annual review."
)


def _texts(entities: tuple[Entity, ...]) -> list[str]:
    return [entity.text for entity in entities]


@pytest.mark.parametrize(
    "raw",
    [
        ANSWER,
        f"```json\n{ANSWER}\n```",
        f"<think>the user wants PII</think>\n{ANSWER}",
        f"<|channel>thought\nlooking<channel|>{ANSWER}",
        f"Here is the result:\n{ANSWER}\nHope this helps.",
        json.dumps(json.loads(ANSWER)["entities"]),
    ],
)
def test_parse_entities_accepts_wrapped_answers(raw):
    entities, complete = parse_entities(raw)
    assert complete
    assert _texts(entities) == ["Ana Lopez", "4111 1111 1111 1111", "ana@example.com"]
    assert entities[0] == Entity("Ana Lopez", "NAME", "Maria Ruiz")


def test_parse_entities_salvages_a_cut_off_answer():
    entities, complete = parse_entities(ANSWER[: ANSWER.index('"ana@example.com"') + 5])
    assert not complete
    assert _texts(entities) == ["Ana Lopez", "4111 1111 1111 1111"]


@pytest.mark.parametrize("raw", ["", "I cannot help with that.", "<think>never closed", '{"entities": "none"}'])
def test_parse_entities_rejects_answers_without_a_list(raw):
    assert parse_entities(raw) == ((), False)


def test_parse_entities_deduplicates_on_exact_text():
    raw = json.dumps({"entities": [{"text": "Ana", "type": "NAME"}, {"text": "Ana", "type": "CITY"}]})
    entities, _ = parse_entities(raw)
    assert entities == (Entity("Ana", "NAME", ""),)


def test_schema_enumerates_the_prompt_types():
    item = json.loads(ENTITIES_SCHEMA_JSON)["properties"]["entities"]["items"]
    assert "DATE_OF_BIRTH" in item["properties"]["type"]["enum"]
    assert item["required"] == ["text", "type", "replacement"]


def test_generic_schema_has_the_same_shape_with_a_free_type():
    generic = json.loads(GENERIC_ENTITIES_SCHEMA_JSON)
    item = generic["properties"]["entities"]["items"]
    assert item["properties"]["type"] == {"type": "string"}
    shared = json.loads(ENTITIES_SCHEMA_JSON)
    del shared["properties"]["entities"]["items"]["properties"]["type"]["enum"]
    assert generic == shared


def test_generic_prompt_drops_the_guideline_and_keeps_the_rules():
    assert not any(kind in GENERIC_SYSTEM_PROMPT for kind in ENTITY_TYPES)
    assert "Do not return" not in GENERIC_SYSTEM_PROMPT
    assert "Copy each value exactly as it is written" in GENERIC_SYSTEM_PROMPT
    assert "realistic fictitious replacement" in GENERIC_SYSTEM_PROMPT


def test_free_form_types_are_masked_untyped_unless_they_name_a_prompt_type():
    text = "Ana works at Acme in Lisbon."
    entities = (Entity("Ana", "name", ""), Entity("Acme", "ORGANIZATION", ""), Entity("Lisbon", "CITY", ""))
    masked, spans, _ = mask_entities(text, entities, "gemma4_e4b_generic")
    assert masked == "[MASKED_PERSON] works at [MASKED_UNKNOWN] in [MASKED_LOCATION]."
    assert [span.label for span in spans] == ["PERSON", UNKNOWN_LABEL, "LOCATION"]


@pytest.mark.parametrize(
    ("text", "value", "expected"),
    [
        ("Ann met Annual Ann.", "Ann", [(0, 3), (15, 18)]),
        ("Call JOHN SMITH now", "John Smith", [(5, 15)]),
        ("Lives at 12  Oak\nLane today", "12 Oak Lane", [(9, 21)]),
        ("患者王小明的电话", "王小明", [(2, 5)]),
        ("Mr. A and A.", "A", []),
        ("no match here", "Bob", []),
    ],
)
def test_find_occurrences(text, value, expected):
    assert find_occurrences(text, value) == expected


def test_mask_entities_masks_every_occurrence_and_keeps_the_rest_verbatim():
    entities, _ = parse_entities(ANSWER)
    masked, spans, unmatched = mask_entities(DOC, entities, "test")
    assert masked == MASKED_DOC
    assert [(s.start, s.end, s.entity_index, s.label) for s in spans] == [
        (5, 14, 0, "PERSON"),
        (26, 45, 1, "CREDIT_CARD"),
        (59, 74, 2, "EMAIL_ADDRESS"),
        (76, 85, 0, "PERSON"),
    ]
    assert unmatched == ()


def test_mask_entities_resolves_overlaps_longest_first_and_types_unknowns():
    entities = (
        Entity("Ana", "NAME", "Eva"),
        Entity("Ana Lopez", "NAME", "Maria Ruiz"),
        Entity("Annual review", "MEDICAL_RECORD", "x"),
        Entity("Zed", "NAME", "Q"),
    )
    masked, spans, unmatched = mask_entities(DOC, entities, "test")
    assert [s.entity_index for s in spans] == [1, 1, 2]
    assert spans[-1].label == UNKNOWN_LABEL
    assert masked.endswith("[MASKED_PERSON], [MASKED_UNKNOWN].")
    assert unmatched == ("Zed",)


@pytest.mark.parametrize(
    ("raw", "truncated", "status"),
    [
        (ANSWER, False, LlmStatus.OK),
        ('{"entities": []}', False, LlmStatus.NO_PII),
        ("sorry", False, LlmStatus.PARSE_ERROR),
        ('{"entities": [{"text": "Ana Lopez", "type": "NAME", "replacement": "M"}, {"te', True, LlmStatus.TRUNCATED),
        ("", True, LlmStatus.TRUNCATED),
    ],
)
def test_resolve_completion_statuses(raw, truncated, status):
    result = resolve_completion(DOC, raw, truncated=truncated, model="m", detector_name="test")
    assert result.status is status
    assert result.model == "m"
    if status in (LlmStatus.PARSE_ERROR, LlmStatus.NO_PII) or not result.entities:
        assert result.text == DOC


def test_apply_surrogates_skips_identity_replacements():
    entities = (
        Entity("Ana Lopez", "NAME", "Maria Ruiz"),
        Entity("4111 1111 1111 1111", "CREDIT_CARD", "4111 1111 1111 1111"),
        Entity("ana@example.com", "EMAIL", ""),
    )
    _, spans, _ = mask_entities(DOC, entities, "test")
    surrogates = apply_surrogates(DOC, entities, spans)
    assert surrogates.text == DOC.replace("Ana Lopez", "Maria Ruiz")
    assert surrogates.unchanged_spans == 2
    assert [dict(entry) for entry in surrogates.ledger] == [
        {"original": "Ana Lopez", "replacement": "Maria Ruiz", "tag": "NAME", "pii_type": "PERSON"},
    ] * 2
    assert align_replacements(DOC, surrogates.text, [("Ana Lopez", "Maria Ruiz")]) == ((5, 14, 0), (76, 85, 0))


SHINRAI_SOURCE = "Dear Mr. Jonathan Pemberley,\nyour date of birth 14/03/1987 is on file. Regards, Maria Lopez"
SHINRAI_ANSWER = (
    "Dear Mr. Ferris Colfax,\nyour date of birth 141996-10-060326 January 1985 is on file. Regards, Felisa Hontanares"
    "\n\n— 4 entities (461 ms) —\n"
    "• PERSON: Jonathan Pemberley → Ferris Colfax (model, 0.99)\n"
    "• DOB: / → 1996-10-06 (model, 0.53)\n"
    "• DOB: /1987 → 26 January 1985 (model, 0.56)\n"
    "• PERSON: Maria Lopez → Felisa Hontanares (validator, 1.00)"
)


def test_parse_shinrai_turns_the_footer_into_a_replayed_ledger():
    result = parse_shinrai(SHINRAI_SOURCE, SHINRAI_ANSWER, "alias-anonymizer")
    assert result.status is LlmStatus.OK
    assert result.text.startswith("Dear Mr. Ferris Colfax,") and result.text.endswith("Felisa Hontanares")
    assert len(result.footer) == 4 and result.footer[1].source == "model"
    assert [entry["original"] for entry in result.ledger] == ["Jonathan Pemberley", "/", "/1987", "Maria Lopez"]
    assert result.ledger[0]["pii_type"] == "PERSON" and result.ledger[1]["pii_type"] == "DATE_OF_BIRTH"


def test_parse_shinrai_takes_the_footer_as_a_set_of_substitutions():
    # Grouped by entity rather than by position, one line too many (Ben Ode is left alone in the body) and the
    # repeated name listed once although both occurrences changed.
    source = "Ana Lopez called. Ben Ode answered. Ana Lopez hung up."
    answer = (
        "Eva Stone called. Ben Ode answered. Eva Stone hung up.\n\n— 2 entities (3 ms) —\n"
        "• PERSON: Ben Ode → Max Roe (model, 0.51)\n"
        "• PERSON: Ana Lopez → Eva Stone (model, 0.99)"
    )
    result = parse_shinrai(source, answer, "m")
    assert result.status is LlmStatus.OK
    assert result.spans == ((0, 9), (36, 45))
    assert [entry["replacement"] for entry in result.ledger] == ["Eva Stone", "Eva Stone"]
    assert [entry.score for entry in result.footer] == [0.99, 0.99]


def test_parse_shinrai_restores_the_sources_trailing_newline():
    source = SHINRAI_SOURCE + "\n"
    assert parse_shinrai(source, SHINRAI_ANSWER, "m").text.endswith("Hontanares\n")


@pytest.mark.parametrize(
    ("answer", "status"),
    [
        (SHINRAI_SOURCE, LlmStatus.NO_PII),
        ("Something else entirely", LlmStatus.NO_FOOTER),
        (SHINRAI_ANSWER.replace("Ferris Colfax,", "Ferris Colfax;"), LlmStatus.BODY_MISMATCH),
        (SHINRAI_SOURCE + "\n\n— 0 entities (12 ms) —\n", LlmStatus.NO_PII),
    ],
)
def test_parse_shinrai_statuses(answer, status):
    result = parse_shinrai(SHINRAI_SOURCE, answer, "m")
    assert result.status is status
    assert result.ledger == ()


# --- HTTP client ------------------------------------------------------------------------------------------------

MODELS = {
    "data": [
        {"id": "alias-code", "root": "Qwen/Qwen3.8-27B-FP8", "owned_by": "vllm"},
        {"id": "alias-anonymizer", "root": None, "owned_by": "innovius"},
    ]
}


def _chat(content: str | None, *, finish: str = "stop", model: str = "alias-code") -> httpx.Response:
    return httpx.Response(
        200, json={"model": model, "choices": [{"message": {"content": content}, "finish_reason": finish}]}
    )


class Server:
    """A scripted Blablador: `/models` from `MODELS`, chat answers popped from a queue."""

    def __init__(self, *answers: httpx.Response) -> None:
        self.answers = list(answers)
        self.chat_requests: list[dict] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json=MODELS)
        self.chat_requests.append(json.loads(request.content))
        return self.answers.pop(0)


def _client(server: Server, tmp_path, model: str = "alias-code") -> BlabladorClient:
    return BlabladorClient(
        model,
        cache_path=tmp_path / "cache.jsonl",
        rpm=6000,
        concurrency=1,
        base_url="https://blablador.test/v1",
        api_key="test-key",
        transport=httpx.MockTransport(server),
        sleep=lambda seconds: None,
    )


def test_client_retries_a_429_and_caches_the_answer(tmp_path):
    server = Server(httpx.Response(429, headers={"retry-after": "0"}), _chat("hello"))
    client = _client(server, tmp_path)
    (answer,) = client.complete_many([{"model": "m", "messages": []}])
    assert answer == Completion("hello", "stop", "alias-code")
    assert len(server.chat_requests) == 2
    assert client.rpm < 6000
    again = _client(Server(), tmp_path)
    assert again.complete_many([{"model": "m", "messages": []}]) == [answer]


def test_client_aborts_on_a_rejected_key(tmp_path):
    plain = httpx.Response(200, text="Please provide a valid API key", headers={"content-type": "text/plain"})
    with pytest.raises(BlabladorAuthError):
        _client(Server(plain), tmp_path).complete_many([{"model": "m"}])


def test_client_retries_other_plain_text_and_gives_up_on_a_400(tmp_path):
    gateway = httpx.Response(200, text="upstream busy", headers={"content-type": "text/plain"})
    server = Server(gateway, _chat("ok"), httpx.Response(400, text="context too long"))
    client = _client(server, tmp_path)
    first, second = client.complete_many([{"n": 1}, {"n": 2}])
    assert first.content == "ok"
    assert isinstance(second, ApiFailure) and second.status_code == 400


def test_client_returns_an_empty_answer_after_repeated_empties(tmp_path):
    client = _client(Server(_chat(None), _chat(""), _chat("  ")), tmp_path)
    assert client.complete_many([{"n": 1}]) == [Completion("", "stop", "alias-code")]


def test_rate_limiter_spaces_requests():
    clock = {"now": 0.0}
    slept: list[float] = []
    limiter = RateLimiter(60, clock=lambda: clock["now"], sleep=slept.append)
    limiter.acquire()
    limiter.acquire()
    assert slept == [1.0]


def test_rate_limiter_slows_once_per_pause():
    clock = {"now": 0.0}
    limiter = RateLimiter(100, clock=lambda: clock["now"], sleep=lambda seconds: None)
    limiter.throttle(30)
    limiter.throttle(30)
    assert limiter.rpm == pytest.approx(80)
    clock["now"] = 31.0
    limiter.throttle(30)
    assert limiter.rpm == pytest.approx(64)


def test_qwen_scrubber_masks_and_refuses_a_repointed_alias(tmp_path):
    server = Server(_chat(ANSWER))
    scrubber = QwenBlabladorScrubber(client=_client(server, tmp_path))
    texts, extra = scrubber.scrub_batch_detailed([DOC, "  "])
    assert texts == [MASKED_DOC, "  "]
    assert extra[STATUS_COLUMN] == ["ok", "empty"]
    assert json.loads(extra[SPANS_COLUMN][0])[0] == [5, 14, 0]
    assert json.loads(extra[ENTITIES_COLUMN][0])[0]["replacement"] == "Maria Ruiz"
    payload = server.chat_requests[0]
    assert payload["chat_template_kwargs"] == {"enable_thinking": False} and payload["temperature"] == 0
    with pytest.raises(BlabladorError, match="refusing"):
        QwenBlabladorScrubber(client=_client(Server(), tmp_path), expected_root_suffix="/Qwen9-1B")



def test_qwen_generic_scrubber_sends_the_generic_prompt_under_its_own_namespace(tmp_path):
    server = Server(_chat(ANSWER))
    guided = QwenBlabladorScrubber(client=_client(server, tmp_path))
    generic = QwenGenericBlabladorScrubber(client=_client(server, tmp_path))
    assert (guided.name, generic.name) == ("qwen38_27b", "qwen38_27b_generic")
    assert guided.cache_key.endswith(":pii-json-v1") and generic.cache_key.endswith(":pii-json-generic-v1")
    generic.scrub_batch([DOC])
    payload = server.chat_requests[-1]
    assert payload["messages"][0]["content"] == GENERIC_SYSTEM_PROMPT
    assert payload["response_format"]["json_schema"]["schema"] == json.loads(GENERIC_ENTITIES_SCHEMA_JSON)

def test_shinrai_scrubber_writes_the_ledger(tmp_path):
    server = Server(_chat(SHINRAI_ANSWER, model="alias-anonymizer"))
    scrubber = ShinraiScrubber(client=_client(server, tmp_path, model="alias-anonymizer"))
    (text,), extra = scrubber.scrub_batch_detailed([SHINRAI_SOURCE])
    assert text.endswith("Felisa Hontanares")
    assert extra[STATUS_COLUMN] == ["ok"]
    assert extra["llm_pack"] == [1]
    assert len(json.loads(extra[REPLACEMENTS_COLUMN][0])) == 4
    assert server.chat_requests[0]["messages"] == [{"role": "user", "content": SHINRAI_SOURCE}]


# --- ShinrAI packing --------------------------------------------------------------------------------------------

PACK_SOURCES = ("Call Ana Lopez today.", "No names here.", "Ana Lopez met Ben Ode.")
PACK_ANSWER = (
    PACK_SEPARATOR.join(("Call Eva Stone today.", "No names here.", "Eva Stone met Max Roe."))
    + "\n\n— 3 entities (9 ms) —\n"
    + "• PERSON: Ana Lopez → Eva Stone (model, 0.99)\n"
    + "• PERSON: Ana Lopez → Eva Stone (model, 0.99)\n"
    + "• PERSON: Ben Ode → Max Roe (model, 0.97)"
)


def test_pack_documents_groups_consecutive_texts_within_the_budget():
    tenth = SHINRAI_PACK_CHARS // 10
    texts = [
        "a" * 3 * tenth, "b" * 3 * tenth, "c" * SHINRAI_PACK_CHARS, f"d{PACK_SEPARATOR}d", "e" * tenth, "f" * tenth
    ]
    assert pack_documents(texts) == [(0, 1), (2,), (3,), (4, 5)]


def test_split_shinrai_pack_gives_each_document_its_own_ledger():
    results = split_shinrai_pack(PACK_SOURCES, PACK_ANSWER, "alias-anonymizer")
    assert [result.text for result in results] == ["Call Eva Stone today.", "No names here.", "Eva Stone met Max Roe."]
    assert [result.status for result in results] == [LlmStatus.OK, LlmStatus.NO_PII, LlmStatus.OK]
    assert [[entry["original"] for entry in result.ledger] for result in results] == [
        ["Ana Lopez"], [], ["Ana Lopez", "Ben Ode"]
    ]
    assert results[2].spans == ((0, 9), (14, 21))


@pytest.mark.parametrize(
    "answer",
    [
        PACK_ANSWER.replace("=" * 24, "=" * 23, 1),
        PACK_ANSWER.replace("No names here.", "No names there."),
    ],
)
def test_split_shinrai_pack_refuses_an_answer_it_cannot_cut_apart(answer):
    assert split_shinrai_pack(PACK_SOURCES, answer, "m") is None


def test_shinrai_scrubber_packs_and_retries_unsplittable_packs_one_by_one(tmp_path):
    singles = [
        _chat("Call Eva Stone today.\n\n— 1 entities (1 ms) —\n• PERSON: Ana Lopez → Eva Stone (model, 0.9)"),
        _chat("No names here."),
        _chat("Eva Stone met Ben Ode.\n\n— 1 entities (1 ms) —\n• PERSON: Ana Lopez → Eva Stone (model, 0.9)"),
    ]
    server = Server(_chat(PACK_ANSWER), _chat(PACK_ANSWER.replace("=" * 24, "-" * 24, 1)), *singles)
    scrubber = ShinraiScrubber(client=_client(server, tmp_path, model="alias-anonymizer"))
    texts, extra = scrubber.scrub_batch_detailed(list(PACK_SOURCES))
    assert texts == ["Call Eva Stone today.", "No names here.", "Eva Stone met Max Roe."]
    assert extra["llm_pack"] == [3, 3, 3]
    assert len(server.chat_requests) == 1
    texts, extra = ShinraiScrubber(
        client=_client(server, tmp_path / "other", model="alias-anonymizer")
    ).scrub_batch_detailed(list(PACK_SOURCES))
    assert texts == ["Call Eva Stone today.", "No names here.", "Eva Stone met Ben Ode."]
    assert extra["llm_pack"] == [1, 1, 1]
    assert extra[STATUS_COLUMN] == ["ok", "no_pii", "ok"]


def test_cache_reads_sibling_files_and_writes_its_own(tmp_path):
    from src.detection_bench.pii_detect.blablador import ResponseCache

    ResponseCache(tmp_path / "qwen38_27b.jsonl").put("a", Completion("x", "stop", "m"))
    ResponseCache(tmp_path / "qwen38_27b.ant.jsonl").put("b", Completion("y", "stop", "m"))
    cache = ResponseCache(tmp_path / "qwen38_27b.ant.jsonl")
    assert cache.get("a") == Completion("x", "stop", "m") and cache.get("b") == Completion("y", "stop", "m")
    assert (tmp_path / "qwen38_27b.ant.jsonl").read_text().count("\n") == 1
    assert ResponseCache(tmp_path / "shinrai_pii.jsonl").get("a") is None
