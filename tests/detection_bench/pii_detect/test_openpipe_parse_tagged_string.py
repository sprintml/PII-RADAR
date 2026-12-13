import pii_redaction.redactor as pii_redactor_module

from src.detection_bench.pii_detect.openpipe_detector import parse_tagged_string


def test_truncated_trailing_open_tag_does_not_raise() -> None:
    clean, annotations = parse_tagged_string("call me at <PII:phone_number>")
    assert clean == "call me at "
    assert annotations == []


def test_wellformed_tags_match_upstream_behaviour() -> None:
    clean, annotations = parse_tagged_string(
        "hi <PII:person_name>Ana Lopez</PII:person_name>!"
    )
    assert clean == "hi Ana Lopez!"
    assert annotations == [(3, 12, "person_name", "Ana Lopez")]


def test_unclosed_tag_mid_string_keeps_upstream_behaviour() -> None:
    # Upstream drops the opening tag and keeps scanning one char at a time; the guarded
    # copy must not change that, only survive the end-of-string case.
    clean, annotations = parse_tagged_string("a <PII:person_name>Bob and more text")
    assert clean == "a Bob and more text"
    assert annotations == []


def test_library_module_is_patched() -> None:
    assert pii_redactor_module.parse_tagged_string is parse_tagged_string
