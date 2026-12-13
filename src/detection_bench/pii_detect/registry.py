"""The detector table: which module implements a name and which constructor knobs it takes."""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .base import BaseScrubber

VLLM_HINT = "vllm==0.19.1 in .venv-vllm via bash_scripts/detection_bench/setup_vllm_venv.sh (transformers fallback)"
BLABLADOR_HINT = "httpx and BLABLADOR_API_KEY (Helmholtz Blablador, api.blablador.fz-juelich.de)"


@dataclass(frozen=True)
class DetectorSpec:
    """Where a detector lives and which of `run_scrub`'s knobs its constructor accepts."""

    module: str
    class_name: str
    pip_hint: str
    gpu: bool = False  # takes device=; run_scrub pins CUDA and refuses num_proc
    batch_size: bool = False  # takes batch_size=
    score_threshold: bool = False  # takes score_threshold=
    modes: tuple[str, ...] = ()  # takes mode=; the accepted mode names, the first one the default
    locale: bool = False  # takes locale= (Faker surrogates under a replace mode)
    model_dir: bool = False  # takes model_dir=; a local export directory (`--model`)
    profile_filter: bool = False  # takes profile_filter=; a named subset of PII-RADAR's profile pool
    checkpoint: bool = False  # takes checkpoint=; one named checkpoint of an export that ships several
    profile_pool: bool = False  # takes profile_pool=; a profile pool cache to sample from instead of the export's
    quantization: bool = False  # takes quantization=; a weight-only scheme for the export's decoder (`--radar-quantization`)
    packed: bool = False  # takes packed=; one padding-free row per batch (`--radar-packed`)


SPECS: Mapping[str, DetectorSpec] = MappingProxyType(
    {
        "presidio": DetectorSpec(
            "presidio_detector", "PresidioDetector", "presidio-analyzer + spacy en_core_web_lg", score_threshold=True
        ),
        "scrubadub": DetectorSpec("scrubadub_detector", "ScrubadubDetector", "scrubadub"),
        "piiranha": DetectorSpec(
            "piiranha_detector", "PiiranhaDetector", "transformers torch sentencepiece", gpu=True, batch_size=True
        ),
        "pplx": DetectorSpec(
            "pplx_detector", "PplxDetector", "transformers>=5.2 torch (trust_remote_code)", gpu=True, batch_size=True
        ),
        "openpipe": DetectorSpec(
            "openpipe_detector", "OpenPipeDetector", "pii-redact", gpu=True, modes=("tag", "redact", "replace"),
            locale=True,
        ),
        "privacy_filter": DetectorSpec(
            "privacy_filter_detector",
            "PrivacyFilterDetector",
            "opf @ git+https://github.com/openai/privacy-filter",
            gpu=True,
        ),
        # `remove` is the delete-everything instruction (`privasis_cleaner` outputs); `replace` asks for surrogate
        # values and is written under the `privasis_cleaner_replace` tag.
        "privasis_cleaner": DetectorSpec(
            "privasis_cleaner", "PrivasisCleanerScrubber", "transformers>=5.6 torch (vllm optional)", gpu=True,
            modes=("remove", "replace"),
        ),
        # Same wrapper on the 4B checkpoint of the card; its own tag so both sizes can be scored side by side.
        # Run it from `.venv-vllm` -- the transformers path generates one padded batch at a time, which cost the
        # 0.6B 52 GPU-h on nemotron alone.
        "privasis_cleaner_4b": DetectorSpec(
            "privasis_cleaner", "PrivasisCleaner4bScrubber", VLLM_HINT, gpu=True,
            modes=("remove", "replace"),
        ),
        "anonymizer_0_6b": DetectorSpec("anonymizer", "Anonymizer0p6bScrubber", VLLM_HINT, gpu=True),
        "anonymizer_1_7b": DetectorSpec("anonymizer", "Anonymizer1p7bScrubber", VLLM_HINT, gpu=True),
        "anonymizer_4b": DetectorSpec("anonymizer", "Anonymizer4bScrubber", VLLM_HINT, gpu=True),
        # Zero-shot prompted instruct LLMs (the shared prompt of `prompted_llm`): JSON entity lists masked as
        # `[MASKED_*]`; `commands/derive_llm_surrogates` builds their `<tag>_replace` twins from the same answers.
        "gemma4_e4b": DetectorSpec("prompted_llm_vllm", "GemmaPromptedScrubber", VLLM_HINT, gpu=True),
        # The prompt ablation: Gemma on the generic PII prompt (no type list, definitions or exclusions). Its outputs
        # go under `data/detection_bench/ablations/` rather than `data/detection_bench/scrubbed/`, so the benchmark
        # evals never list it as a system.
        "gemma4_e4b_generic": DetectorSpec(
            "prompted_llm_vllm", "GemmaGenericPromptedScrubber", VLLM_HINT, gpu=True
        ),
        "qwen38_27b": DetectorSpec("blablador", "QwenBlabladorScrubber", BLABLADOR_HINT),
        # The prompt ablation on Qwen: the generic PII prompt, answers cached apart from the guided run's.
        "qwen38_27b_generic": DetectorSpec("blablador", "QwenGenericBlabladorScrubber", BLABLADOR_HINT),
        # innovius' ShinrAI PII 1.3 behind Blablador's `alias-anonymizer`: a rewriter whose audit footer is its ledger.
        "shinrai_pii": DetectorSpec("blablador", "ShinraiScrubber", BLABLADOR_HINT),
        # `--score-threshold` is the minimum edit confidence, i.e. the complement of PII-RADAR's `copy_thr`. `radar`
        # keeps the model's rewrite (default export `outputs/hub/PII-RADAR`); `redact` masks the gated spans as
        # `[MASKED_PII]` (default export `outputs/hub/PII-RADAR-detection`, gate only) and is written under the
        # `radar_redact` tag.
        "radar": DetectorSpec(
            "radar", "RadarScrubber", "transformers>=5 torch + a local PII-RADAR export (RADAR_MODEL_DIR)",
            gpu=True, score_threshold=True, modes=("radar", "redact"), model_dir=True, profile_filter=True,
            checkpoint=True, profile_pool=True, quantization=True, packed=True,
        ),
    }
)


def get_spec(name: str) -> DetectorSpec:
    spec = SPECS.get(name)
    if spec is None:
        raise KeyError(f"Detector '{name}' not found. Available detectors: {list_detectors()}")
    return spec


def names_where(**flags: bool) -> frozenset[str]:
    """Detector names whose spec matches every given boolean flag, e.g. `names_where(gpu=True)`."""
    return frozenset(
        name for name, spec in SPECS.items() if all(getattr(spec, flag) is value for flag, value in flags.items())
    )


def get_detector(name: str, **kwargs: Any) -> BaseScrubber:
    """Instantiate a detector by name, importing its module lazily.

    Raises KeyError for an unknown name and ImportError when its optional dependencies are missing.
    """
    spec = get_spec(name)
    try:
        module = importlib.import_module(f".{spec.module}", package=__package__)
    except ImportError as exc:
        raise ImportError(
            f"Detector '{name}' requires optional dependencies ({spec.pip_hint}); "
            f"install them into this repository's env (see pyproject.toml / README.md). Original error: {exc!r}"
        ) from exc
    return getattr(module, spec.class_name)(**kwargs)


def list_detectors() -> list[str]:
    """Return all registered detector names, sorted."""
    return sorted(SPECS)


def is_registered(name: str) -> bool:
    return name in SPECS
