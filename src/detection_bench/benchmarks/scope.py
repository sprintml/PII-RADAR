"""What each scrubber promises to find, so it can be judged inside that promise.

The benchmarks annotate far more kinds than any scrubber advertises (Nemotron 43 labels, Privasis free-form
attributes), so the headline recall mixes detection quality with vocabulary coverage. This module states each
scrubber's scope and folds it into the eval:

- A masker's scope is the set of mask labels its default label map can emit; a gold span is in scope when one
  of those labels is equivalent to the gold label (`GT_KIND_BY_MASK_LABEL`, the same one-to-many table type
  accuracy uses). Privacy Filter is the exception: it writes OPF's eight categories under the shared names,
  which promise less than the categories do, so its claim is the model card's (`KINDS_BY_MASKER`).
  A rewriter's scope is read off its prompt (`KINDS_BY_REWRITER`, a stated convention);
  PII-RADAR's, in both modes, off its 21-field profile schema, since its `radar_redact` mask label is untyped.
- The mirror image on the precision side is the benchmark's scope: a detection whose label names no kind the
  benchmark annotates (Presidio `DATE_TIME` on SPY, which has no date gold) can be neither confirmed nor
  refuted and is left out of the in-scope precision. Untyped detections (`UNKNOWN`, untyped ledger pairs) stay in.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from types import MappingProxyType

import pandas as pd

from ..common.scrubber_names import (
    RADAR_ABLATION_TAGS,
    RADAR_CHECKPOINT_TAGS,
    base_scrubber,
    is_rewrite_scrubber,
    presidio_threshold,
)
from ..random_split.leak_metrics import IGNORED_GT_TYPE, NO_GT_TYPE
from .eval import (
    FRAME_KEY_COLS,
    FULL,
    OUTCOMES,
    PARTIAL,
    PRIMARY_TRACK,
    VALUE_TRACK,
    detection_confusion,
    outcome_counts,
    split_key,
)
from .labels import GT_KIND_BY_MASK_LABEL, PII_KINDS

# Mask labels each masker can emit: the values of its default label map (`DEFAULT_*_LABEL_MAPPING`), pinned
# here so the notebook never imports the detector stacks; `tests/detection_bench/benchmarks/test_scope.py` checks the copies.
# Scrubadub lists only the types its default en_US detectors load (`ScrubadubDetector().supported_entities`):
# the mapping also names ADDRESS / NAME / POSTALCODE, which need plugins the runs did not install.
# OpenPipe in radar mode keeps the full tag set because every tag has a Faker category.
_OPENPIPE_LABELS = frozenset(
    {
        "AGE",
        "BANKING_NUMBER",
        "CREDENTIAL",
        "CREDIT_CARD",
        "DATE_TIME",
        "DEMOGRAPHIC",
        "DOMAIN",
        "EMAIL_ADDRESS",
        "GENDER",
        "ID_NUMBER",
        "LOCATION",
        "MEDICAL_CONDITION",
        "NATIONALITY",
        "ORGANIZATION",
        "PASSWORD",
        "PERSON",
        "PERSONAL_ID",
        "PHONE_NUMBER",
        "RELIGIOUS_AFFILIATION",
    }
)
# The mask labels the prompted LLMs write (`pii_detect.prompted_llm.MASK_LABEL_BY_TYPE` values, plus `UNKNOWN` for an
# off-list type where the answer schema is not enforced).
_PROMPTED_LLM_LABELS = frozenset(
    {
        "ACCOUNT_NUMBER",
        "CREDIT_CARD",
        "DATE_OF_BIRTH",
        "DRIVERS_LICENSE",
        "EMAIL_ADDRESS",
        "IP_ADDRESS",
        "LOCATION",
        "NATIONAL_ID",
        "PERSON",
        "PHONE_NUMBER",
        "SSN",
        "UNKNOWN",
        "US_ITIN",
        "US_PASSPORT",
        "ZIP_CODE",
    }
)
MASK_LABELS_BY_SCRUBBER: Mapping[str, frozenset[str]] = MappingProxyType(
    {
        "presidio": frozenset(
            {
                "CREDIT_CARD",
                "DATE_TIME",
                "EMAIL_ADDRESS",
                "IBAN_CODE",
                "IP_ADDRESS",
                "LOCATION",
                "MEDICAL_LICENSE",
                "NRP",
                "PERSON",
                "PHONE_NUMBER",
                "URL",
                "US_BANK_NUMBER",
                "US_DRIVER_LICENSE",
                "US_ITIN",
                "US_PASSPORT",
                "US_SSN",
            }
        ),
        "piiranha": frozenset(
            {
                "ACCOUNT_NUMBER",
                "CREDIT_CARD",
                "DATE_OF_BIRTH",
                "DRIVERS_LICENSE",
                "EMAIL_ADDRESS",
                "LOCATION",
                "NATIONAL_ID",
                "PASSWORD",
                "PERSON",
                "PHONE_NUMBER",
                "SSN",
                "USERNAME",
            }
        ),
        # The nine PII-TRACE classes of pplx-pii-masking; `UNKNOWN` (`other_pii`) names no kind, so it adds
        # nothing to the claim but is listed because the masker emits it.
        "pplx": frozenset(
            {
                "ACCOUNT_OR_ID",
                "DATE_TIME",
                "EMAIL_ADDRESS",
                "LOCATION",
                "PERSON_OR_HANDLE",
                "PHONE_NUMBER",
                "SECRET",
                "UNKNOWN",
                "URL_OR_IP",
            }
        ),
        "scrubadub": frozenset(
            {"CREDENTIAL", "CREDIT_CARD", "EMAIL_ADDRESS", "PHONE_NUMBER", "URL", "USERNAME", "US_SSN"}
        ),
        # The shared names the wrapper writes for OPF's eight categories; what those categories cover is wider
        # than the shared names suggest, so the claim is read off the model card instead (`PRIVACY_FILTER_KINDS`).
        "privacy_filter": frozenset(
            {"ACCOUNT_NUMBER", "DATE_TIME", "EMAIL_ADDRESS", "LOCATION", "PERSON", "PHONE_NUMBER", "SECRET", "URL"}
        ),
        "openpipe": _OPENPIPE_LABELS,
        "openpipe_radar": _OPENPIPE_LABELS,
        "gemma4_e4b": _PROMPTED_LLM_LABELS,
        "qwen38_27b": _PROMPTED_LLM_LABELS,
    }
)
# A specialised recogniser whose equivalence entry is a catch-all kind: Presidio's MEDICAL_LICENSE masks are
# judged right over GENERIC_ID spans, but a medical-licence pattern is no promise to find arbitrary ids.
NARROW_MASK_LABELS = frozenset({"MEDICAL_LICENSE"})

# Kind groups the rewriter prompts name. "IDs" and "other private identifiers" are read as every identifier
# kind the benchmarks carry, credentials included; quasi-identifiers (occupation, gender, ...) are not claimed.
_ADDRESS_KINDS = ("ADDRESS", "STREET", "CITY", "ZIPCODE", "BUILDING_NUMBER")
_GOVERNMENT_ID_KINDS = ("SSN", "NATIONAL_ID", "PASSPORT", "DRIVER_LICENSE", "TAX_ID", "GENERIC_ID")
_ACCOUNT_KINDS = ("ACCOUNT_NUMBER", "IBAN", "CREDIT_CARD")
_OTHER_IDENTIFIER_KINDS = (
    "USERNAME",
    "IPV4",
    "IPV6",
    "MAC",
    "PASSWORD",
    "PASS",
    "PIN",
    "API_KEY",
    "HTTP_COOKIE",
    "CVV",
    "LICENSE_PLATE",
    "VEHICLE_IDENTIFIER",
    "BIOMETRIC_IDENTIFIER",
)
# nvidia/Privasis-Cleaner prompt: "names, addresses, emails, phone numbers, dates of birth, identification
# numbers, URLs, account numbers, and other private identifiers". Addresses include the country line.
PRIVASIS_CLEANER_KINDS = frozenset(
    {
        "PERSON_NAME",
        *_ADDRESS_KINDS,
        "COUNTRY",
        "EMAIL",
        "PHONE",
        "DOB",
        *_GOVERNMENT_ID_KINDS,
        "URL",
        *_ACCOUNT_KINDS,
        *_OTHER_IDENTIFIER_KINDS,
    }
)
# eternisai Anonymizer prompt: personal names, companies / organisations, locations (street addresses, buildings,
# towns; countries, states and big cities are explicitly KEPT), dates & times (birthdays, timestamps),
# identifiers (emails, phones, IDs, URLs, account numbers). Monetary values have no gold kind.
ANONYMIZER_KINDS = frozenset(
    {
        "PERSON_NAME",
        "ORGANIZATION",
        *_ADDRESS_KINDS,
        "DATE",
        "DOB",
        "TIME",
        "EMAIL",
        "PHONE",
        *_GOVERNMENT_ID_KINDS,
        "URL",
        *_ACCOUNT_KINDS,
        *_OTHER_IDENTIFIER_KINDS,
    }
)
# PII-RADAR has no prompt: its promise is the 21-field profile schema it was trained to edit (`PROFILE_FIELDS` of the
# exported model: region, sex, given/last name, email, date of birth, age, city, state, postcode, country, address,
# national id, tax id, passport, driver licence, card number/expiry/cvv, phone, ip). Organisations, account
# numbers, URLs, credentials and free dates are outside the schema and so outside the claim.
RADAR_KINDS = frozenset(
    {
        "PERSON_NAME",
        "SEX",
        "GENDER",
        "EMAIL",
        "PHONE",
        "DOB",
        "AGE",
        *_ADDRESS_KINDS,
        "COUNTRY",
        "NATIONAL_ID",
        "SSN",
        "TAX_ID",
        "PASSPORT",
        "DRIVER_LICENSE",
        "CREDIT_CARD",
        "CARD_EXPIRY",
        "CVV",
        "IPV4",
        "IPV6",
    }
)
# The benchmaxx revision is trained on the 27-field v2 profile schema of the PII-RADAR training data: the 21
# fields above plus username, url, employer, occupation, generic_id and iban. Its mixture renders every PII type, so
# it claims all of `PII_KINDS` (the iban field brings ACCOUNT_NUMBER) and the new fields' kinds; occupation is a
# quasi-identifier, which no rewriter claims.
RADAR_BENCHMAXX_KINDS = (
    RADAR_KINDS | frozenset(PII_KINDS) | frozenset({"USERNAME", "URL", "ORGANIZATION", "GENERIC_ID", *_ACCOUNT_KINDS})
)
# OpenAI Privacy Filter's eight categories, with the coverage its model card states (§6.1 "Label Taxonomy",
# `https://cdn.openai.com/pdf/c66281ed-b638-456a-8ce1-97e9f5264a90/OpenAI-Privacy-Filter-Model-Card.pdf`, and the
# card's own mapping of the pii-masking-300k types onto them). The wrapper writes them as the shared mask labels
# (`private_person` as `PERSON`, `account_number` as `ACCOUNT_NUMBER`, ...), which are narrower than what OPF
# promises, so the claim is read off the card rather than derived from the labels:
# - `private_person` ("including usernames and handles that identify a specific person") also claims USERNAME.
# - `account_number` ("a credit card number, bank account number, or other account identifier") is OPF's only
#   numeric-identifier class, so the document numbers the card files there (idcard, passport, driverlicense,
#   socialnumber, taxnum, docnum, iban, bic, cryptoaddress) are claimed too.
# - `private_url` ("a web URL or IP address") also claims IPV4 / IPV6.
# - `private_address` ("a specific location or address associated with a private person": street, building, city,
#   postcode, geocoord) claims no COUNTRY, unlike the shared LOCATION label.
# - `private_date` covers dob, date and cardexpiry; `secret` ("an API key, password, or other credential") the
#   card's otp / pass / pin.
PRIVACY_FILTER_KINDS = frozenset(
    {
        "PERSON_NAME",
        "USERNAME",
        "EMAIL",
        "PHONE",
        *_ADDRESS_KINDS,
        "DOB",
        "DATE",
        "CARD_EXPIRY",
        "URL",
        "IPV4",
        "IPV6",
        *_ACCOUNT_KINDS,
        *_GOVERNMENT_ID_KINDS,
        "PASSWORD",
        "PASS",
        "API_KEY",
        "PIN",
        "HTTP_COOKIE",
    }
)
# The zero-shot prompted LLMs (`pii_detect.prompted_llm.SYSTEM_PROMPT`) are asked for exactly the eval's identifier
# kinds: names, e-mail, phone, address / city / postal code, date of birth, card, bank account, SSN, national id,
# passport, driver's licence, tax id and IP address. Their masker outputs and `_replace` twins claim the same.
PROMPTED_LLM_KINDS = frozenset(PII_KINDS)
PROMPTED_MASKERS = frozenset({"gemma4_e4b", "qwen38_27b"})
# ShinrAI PII 1.3 (innovius, `https://huggingface.co/innovius/shinrai-pii-m-v1.3`): no prompt, so the claim is its
# model card's 19 heads -- PERSON, CITY, STREET, ORG, EMAIL, USERNAME, URL, PHONE, ACCOUNT (IBAN), CARD, WALLET,
# NATIONAL_ID, DOB, PLATE, NETADDR, SECRET, POSTAL_CODE, CUSTOMER_ID, CODENAME -- read through the same
# equivalences the mask labels use: STREET / CITY / POSTAL_CODE cover the address kinds, NATIONAL_ID also SSN and
# TAX_ID (as Piiranha's NATIONAL_ID label does), NETADDR both IP versions, SECRET the credentials, CUSTOMER_ID a
# generic id. WALLET and CODENAME have no gold kind; passport and driver's licence numbers have no head.
SHINRAI_KINDS = frozenset(
    {
        "PERSON_NAME",
        *_ADDRESS_KINDS,
        "ORGANIZATION",
        "EMAIL",
        "USERNAME",
        "URL",
        "PHONE",
        "ACCOUNT_NUMBER",
        "IBAN",
        "CREDIT_CARD",
        "NATIONAL_ID",
        "SSN",
        "TAX_ID",
        "DOB",
        "LICENSE_PLATE",
        "IPV4",
        "IPV6",
        "PASSWORD",
        "PASS",
        "API_KEY",
        "PIN",
        "HTTP_COOKIE",
        "GENERIC_ID",
    }
)
# Rewriters whose `KINDS_BY_REWRITER` entry is read off a model card rather than a prompt.
MODEL_CARD_REWRITERS = frozenset({"shinrai_pii"})
# Maskers whose promise is stated somewhere other than their label map, keyed like `KINDS_BY_REWRITER`.
KINDS_BY_MASKER: Mapping[str, frozenset[str]] = MappingProxyType(
    {
        "privacy_filter": PRIVACY_FILTER_KINDS,
        "gemma4_e4b": PROMPTED_LLM_KINDS,
        "qwen38_27b": PROMPTED_LLM_KINDS,
    }
)

KINDS_BY_REWRITER: Mapping[str, frozenset[str]] = MappingProxyType(
    {
        "privasis_cleaner": PRIVASIS_CLEANER_KINDS,
        # The replace instruction names the same categories, only asks for surrogates instead of deletions;
        # the 4B checkpoint is the same model card, so both of its tags claim the same kinds.
        "privasis_cleaner_replace": PRIVASIS_CLEANER_KINDS,
        "privasis_cleaner_4b": PRIVASIS_CLEANER_KINDS,
        "privasis_cleaner_4b_replace": PRIVASIS_CLEANER_KINDS,
        "anonymizer_0_6b": ANONYMIZER_KINDS,
        "anonymizer_1_7b": ANONYMIZER_KINDS,
        "anonymizer_4b": ANONYMIZER_KINDS,
        "radar": RADAR_KINDS,
        # A second training run of the same editor on the same profile schema.
        "radar_cosine": RADAR_KINDS,
        # The text-conditioned release: same 21 `profile_fields` in its config, so the same promise.
        "radar_text": RADAR_KINDS,
        # Its 09-16 predecessor: the same schema, so the promise does not move between the two checkpoints.
        "radar_text_eq_fft": RADAR_KINDS,
        # The 09-18 rank-64 LoRA revision of the dense `radar` release: same schema, same promise.
        "radar_lora64": RADAR_KINDS,
        # The same LoRA run with copy and edit losses weighted 1.0 instead of 0.1 (revision `lora_eq`).
        "radar_lora_eq": RADAR_KINDS,
        # The rank-64 LoRA run on the full 30-language mixture rather than the 300k stride (revision `lora_full`).
        "radar_lora_full": RADAR_KINDS,
        # The 300k LoRA run with the edit loss weighted 2.0, copy left at 0.1 (revision `lora_2x`).
        "radar_lora_2x": RADAR_KINDS,
        # The 300k LoRA run at rank 8 instead of rank 64 (revision `lora8`).
        "radar_lora8": RADAR_KINDS,
        # The rank-8 run with the edit loss weighted 2.0 and 10.0 (revisions `lora8_2x`, `lora8_10x`): the
        # loss weights move, the profile schema does not, so the promise is unchanged.
        "radar_lora8_2x": RADAR_KINDS,
        "radar_lora8_10x": RADAR_KINDS,
        # `lora_2x` fine-tuned one pass on 100k IP-inserted templates (revision `radar_ip_gurom`, 09-24).
        "radar_ip_gurom": RADAR_KINDS,
        # Rank-64 LoRA from scratch on the full mixture plus the 100k IP-inserted templates (revision `final_radar`, 09-25).
        "radar_final": RADAR_KINDS,
        # `final_radar` recipe on IP templates rebuilt 09-25: the address stands unlabelled before a random word
        # (revision `pii_radar`).
        "pii_radar": RADAR_KINDS,
        # The same export sampling its profiles from a bank of default Faker (en_US) profiles instead of ours
        # (`run_scrub --radar-profile-pool`, 11-06): same model and schema, so the promise is unchanged.
        "pii_radar_fakerpool": RADAR_KINDS,
        # The same export sampling from our profiles with their fields mixed across people (11-07); same schema.
        "pii_radar_mixedpool": RADAR_KINDS,
        # The same export with packed batches (11-07): same model and schema, so the promise is unchanged.
        "pii_radar_packed": RADAR_KINDS,
        # The same IP-template recipe as a LoRA over Qwen3-4B (revision `qwen3_4b_full`): 21 `profile_fields` in its config.
        "radar_qwen3_4b_full": RADAR_KINDS,
        # The same export with its decoder quantized on load (`run_scrub --radar-quantization int8` / `nf4`, 10-23):
        # the trained tensors and the profile schema are untouched, so the promise is unchanged.
        "radar_qwen3_4b_full_int8": RADAR_KINDS,
        "radar_qwen3_4b_full_nf4": RADAR_KINDS,
        # The benchmaxx revision (10-11) and its step-7810 stop: the gate was trained on the 27-field schema whichever
        # pool the run samples surrogates from (v2 for `_v2pool`, v1 for `_stop7810`), so both claim the 27 fields.
        "radar_benchmaxx_v2pool": RADAR_BENCHMAXX_KINDS,
        "radar_benchmaxx_stop7810": RADAR_BENCHMAXX_KINDS,
        # Four target profiles per prefix (revision `multiperson`, 10-21), each on the 21-field v1 schema.
        "pii_radar_multipersonal": RADAR_KINDS,
        # Every checkpoint of that recipe's seed-33243 rerun (revision `radar_ckpts`): training moves, the schema not.
        **dict.fromkeys(RADAR_CHECKPOINT_TAGS, RADAR_KINDS),
        # The step-7810 ablations of the same recipe (revisions `abl_*`): attention, backbone, objective, loss weights
        # and even the unconditioned run are trained on the same profile schema, so the promise is unchanged.
        **dict.fromkeys(RADAR_ABLATION_TAGS, RADAR_KINDS),
        # The gate-only export under `--mode redact`: a masker, but its one label (`PII`) names no class, so the
        # promise is still the schema.
        "radar_redact": RADAR_KINDS,
        # The prompted LLMs' surrogate twins: the masker's own answer with its replacements swapped in.
        "gemma4_e4b_replace": PROMPTED_LLM_KINDS,
        "qwen38_27b_replace": PROMPTED_LLM_KINDS,
        "shinrai_pii": SHINRAI_KINDS,
    }
)

SCOPE_SOURCE_LABELS = "mask labels"
SCOPE_SOURCE_PROMPT = "prompt"
SCOPE_SOURCE_MODEL_CARD = "model card"


def scope_source(scrubber: str) -> str:
    """Where a scrubber's promise is read from: its label map, its prompt or its model card."""
    base = base_scrubber(scrubber)
    if base in MODEL_CARD_REWRITERS:
        return SCOPE_SOURCE_MODEL_CARD
    if base in KINDS_BY_REWRITER or base in PROMPTED_MASKERS:
        return SCOPE_SOURCE_PROMPT
    return SCOPE_SOURCE_MODEL_CARD if base in KINDS_BY_MASKER else SCOPE_SOURCE_LABELS


def claimed_mask_labels(scrubber: str) -> frozenset[str]:
    base = base_scrubber(scrubber)
    if base in KINDS_BY_REWRITER:
        return frozenset()
    return MASK_LABELS_BY_SCRUBBER[base]


def claimed_kinds(scrubber: str) -> frozenset[str]:
    # A saved masked twin inherits the original detector's claimed categories.
    base = base_scrubber(scrubber.removesuffix("_masked"))
    # A stated scope (a rewriter's prompt, a masker's model card) wins over the one its labels imply.
    stated = KINDS_BY_REWRITER.get(base, KINDS_BY_MASKER.get(base))
    if stated is not None:
        return stated
    return frozenset(
        kind
        for label in MASK_LABELS_BY_SCRUBBER[base] - NARROW_MASK_LABELS
        for kind in GT_KIND_BY_MASK_LABEL.get(label, ())
    )


def in_scope(scrubber: str, gold_label: str) -> bool:
    return gold_label in claimed_kinds(scrubber)


def benchmark_gold_labels(span_eval: Mapping[str, object]) -> frozenset[str]:
    """Gold labels a file carries, from the value track (counted for every record of every scrubber)."""
    return frozenset(outcome_counts(span_eval, VALUE_TRACK))


def in_benchmark_scope(detection_label: str, gold_labels: frozenset[str]) -> bool:
    """Whether a detection label names a kind the benchmark annotates; untyped labels are always in scope."""
    kinds = GT_KIND_BY_MASK_LABEL.get(detection_label)
    if kinds is None:
        return True
    return any(kind in gold_labels for kind in kinds)


def _ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else math.nan


def scoped_recall(span_eval: Mapping[str, object], scrubber: str, track: str = PRIMARY_TRACK) -> dict[str, float]:
    """Recall over the gold spans a scrubber claims, next to the share of spans that claim covers."""
    kinds = claimed_kinds(scrubber)
    total: Counter = Counter()
    claimed: Counter = Counter()
    for label, counts in outcome_counts(span_eval, track).items():
        total.update(counts)
        if label in kinds:
            claimed.update(counts)
    n = sum(total.values())
    n_in_scope = sum(claimed.values())
    return {
        "n": n,
        "in_scope_n": n_in_scope,
        "in_scope_share": _ratio(n_in_scope, n),
        **{f"in_scope_{outcome}": claimed.get(outcome, 0) for outcome in OUTCOMES},
        "recall_strict": _ratio(total.get(FULL, 0), n),
        "recall_strict_in_scope": _ratio(claimed.get(FULL, 0), n_in_scope),
        "recall_lenient_in_scope": _ratio(claimed.get(FULL, 0) + claimed.get(PARTIAL, 0), n_in_scope),
    }


def _split_confusion(confusion: Mapping[str, int], gold_labels: frozenset[str]) -> dict[str, int]:
    """Hits and false positives of a confusion, in and out of the benchmark's scope; ignore-span rows are dropped."""
    counts: Counter = Counter()
    for key, count in confusion.items():
        detection_label, gold_label = split_key(key)
        if gold_label == IGNORED_GT_TYPE:
            continue
        verdict = "fp" if gold_label == NO_GT_TYPE else "tp"
        prefix = "" if in_benchmark_scope(detection_label, gold_labels) else "excluded_"
        counts[f"{prefix}{verdict}"] += count
    return {name: counts[name] for name in ("tp", "fp", "excluded_tp", "excluded_fp")}


def scoped_precision(span_eval: Mapping[str, object]) -> dict[str, float | str | None]:
    """Precision over the detections whose label names a kind the benchmark annotates, next to the unscoped one.

    `excluded` counts the detections left out (typed, but of a kind the benchmark has no gold for); detections over
    ignore spans never enter either number. Both numbers are the relaxed (overlap) reading of `eval.detection_prf`:
    the containment spills of the strict mode are not applied here.
    """
    confusion, source, _ = detection_confusion(span_eval)
    split = _split_confusion(confusion, benchmark_gold_labels(span_eval))
    excluded = split["excluded_tp"] + split["excluded_fp"]
    all_tp = split["tp"] + split["excluded_tp"]
    all_fp = split["fp"] + split["excluded_fp"]
    return {
        **split,
        "excluded": excluded,
        "excluded_share": _ratio(excluded, all_tp + all_fp),
        "precision": _ratio(all_tp, all_tp + all_fp),
        "precision_in_scope": _ratio(split["tp"], split["tp"] + split["fp"]),
        "precision_source": source,
    }


def _f1(precision: float, recall: float) -> float:
    if math.isnan(precision) or math.isnan(recall):
        return math.nan
    return _ratio(2 * precision * recall, precision + recall)


def _keys(result: Mapping[str, object]) -> dict[str, object]:
    scrubber = str(result["scrubber"])
    return {
        **{col: result[col] for col in FRAME_KEY_COLS},
        "base_scrubber": base_scrubber(scrubber),
        "threshold": presidio_threshold(scrubber),
        "rewrite": is_rewrite_scrubber(scrubber),
    }


def scope_frame(results: Iterable[Mapping[str, object]]) -> pd.DataFrame:
    """One row per (benchmark, scrubber): all-spans metrics next to their in-scope counterparts.

    `f1_in_scope` pairs the in-scope precision with the in-scope strict recall on the track the precision came
    from (aligned for masks, primary for ledgers), exactly as `detection_prf` pairs the unscoped ones.
    """
    rows = []
    for result in results:
        span_eval = result["span_eval"]
        scrubber = str(result["scrubber"])
        _, _, recall_track = detection_confusion(span_eval)
        primary = scoped_recall(span_eval, scrubber, PRIMARY_TRACK)
        on_precision_track = scoped_recall(span_eval, scrubber, recall_track)
        precision = scoped_precision(span_eval)
        gold_labels = benchmark_gold_labels(span_eval)
        claimed = claimed_kinds(scrubber)
        rows.append(
            {
                **_keys(result),
                "scope_source": scope_source(scrubber),
                "benchmark_labels": len(gold_labels),
                "claimed_labels_present": len(gold_labels & claimed),
                "gold_spans": primary["n"],
                "in_scope_spans": primary["in_scope_n"],
                "in_scope_share": primary["in_scope_share"],
                "recall_strict": primary["recall_strict"],
                "recall_strict_in_scope": primary["recall_strict_in_scope"],
                "recall_lenient_in_scope": primary["recall_lenient_in_scope"],
                "recall_gain": primary["recall_strict_in_scope"] - primary["recall_strict"],
                "precision": precision["precision"],
                "precision_in_scope": precision["precision_in_scope"],
                "precision_source": precision["precision_source"],
                "detections_excluded_share": precision["excluded_share"],
                "f1": _f1(precision["precision"], on_precision_track["recall_strict"]),
                "f1_in_scope": _f1(precision["precision_in_scope"], on_precision_track["recall_strict_in_scope"]),
                "file": result["file"],
            }
        )
    return pd.DataFrame(rows)


def scope_label_frame(results: Iterable[Mapping[str, object]], track: str = PRIMARY_TRACK) -> pd.DataFrame:
    """Long table: one row per (file, gold label) with its outcome counts and whether the scrubber claims it."""
    rows = []
    for result in results:
        scrubber = str(result["scrubber"])
        kinds = claimed_kinds(scrubber)
        for label, counts in outcome_counts(result["span_eval"], track).items():
            n = sum(counts.values())
            rows.append(
                {
                    **_keys(result),
                    "label": label,
                    "claimed": label in kinds,
                    "n": n,
                    **{outcome: counts.get(outcome, 0) for outcome in OUTCOMES},
                    "recall_strict": _ratio(counts.get(FULL, 0), n),
                    "recall_lenient": _ratio(counts.get(FULL, 0) + counts.get(PARTIAL, 0), n),
                }
            )
    return pd.DataFrame(
        rows,
        columns=[*FRAME_KEY_COLS, "base_scrubber", "threshold", "rewrite", "label", "claimed", "n", *OUTCOMES,
                 "recall_strict", "recall_lenient"],
    )


def claims_matrix(labels: Sequence[str], scrubbers: Sequence[str]) -> pd.DataFrame:
    """Boolean table gold label x scrubber id: does the scrubber promise the label?"""
    return pd.DataFrame(
        {scrubber: [in_scope(scrubber, label) for label in labels] for scrubber in scrubbers},
        index=pd.Index(labels, name="label"),
    )


def out_of_scope_labels(span_eval: Mapping[str, object], scrubber: str, track: str = PRIMARY_TRACK, *, top: int = 3) -> list[tuple[str, int]]:
    """The largest gold labels a scrubber does not claim in one file, `(label, spans)` by support."""
    kinds = claimed_kinds(scrubber)
    counts = Counter(
        {label: sum(outcomes.values()) for label, outcomes in outcome_counts(span_eval, track).items() if label not in kinds}
    )
    return counts.most_common(top)


__all__ = [
    "ANONYMIZER_KINDS",
    "KINDS_BY_MASKER",
    "KINDS_BY_REWRITER",
    "MASK_LABELS_BY_SCRUBBER",
    "NARROW_MASK_LABELS",
    "PRIVACY_FILTER_KINDS",
    "PRIVASIS_CLEANER_KINDS",
    "benchmark_gold_labels",
    "claimed_kinds",
    "claimed_mask_labels",
    "claims_matrix",
    "in_benchmark_scope",
    "in_scope",
    "out_of_scope_labels",
    "scope_frame",
    "scope_label_frame",
    "scope_source",
    "scoped_precision",
    "scoped_recall",
]
