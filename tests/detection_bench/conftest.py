"""Skip the scrubber benchmark's tests when its optional extra is not installed."""

import importlib.util

# The suite needs the optional `detection-bench` extra; without it the directory is skipped rather than
# failing collection on import errors.
EXTRA_MODULES = (
    "dateparser",
    "httpx",
    "icu",
    "matplotlib",
    "nbformat",
    "opf",
    "pandas",
    "phonenumbers",
    "pii_redaction",
    "presidio_analyzer",
    "rapidfuzz",
    "scipy",
    "scrubadub",
    "seaborn",
    "sklearn",
    "stdnum",
    "tldextract",
    "typer",
)
MISSING = tuple(name for name in EXTRA_MODULES if importlib.util.find_spec(name) is None)

if MISSING:
    collect_ignore_glob = ["*"]

    def pytest_report_header(config):
        return (
            "tests/detection_bench skipped: the detection-bench extra is not installed "
            f"(missing: {', '.join(MISSING)})"
        )
