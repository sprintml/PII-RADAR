"""Shared fixtures for the PII quality tests."""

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

else:
    from datetime import date

    import pytest

    from src.detection_bench.pii_quality import gazetteers
    from src.detection_bench.pii_quality.taxonomy import Kind
    from src.detection_bench.pii_quality.verdict import ValueContext

    REFERENCE_DATE = date(2026, 1, 1)

    @pytest.fixture(autouse=True)
    def isolate_reference_data(tmp_path_factory, monkeypatch):
        """Point the gazetteers at an empty directory for every test.

        Without this a test's outcome depends on whether the 400 MB reference download happens to be
        present on the machine running it, which is how a suite starts passing in CI and failing on a
        workstation. Tests that want the lookups build their own miniature sets.
        """
        empty = tmp_path_factory.mktemp("no_reference_data")
        monkeypatch.setattr(gazetteers, "REFERENCE_DIR", empty)
        monkeypatch.setattr(gazetteers, "POSTAL_DIR", empty / "postal")
        gazetteers.load_set.cache_clear()
        gazetteers.postal_places.cache_clear()
        yield
        gazetteers.load_set.cache_clear()
        gazetteers.postal_places.cache_clear()

    @pytest.fixture
    def make_context():
        """Build a ValueContext for one kind, with everything else defaulted."""

        def build(kind: Kind, **overrides) -> ValueContext:
            return ValueContext(
                dataset=overrides.pop("dataset", "test"),
                label=overrides.pop("label", str(kind)),
                kind=kind,
                reference_date=overrides.pop("reference_date", REFERENCE_DATE),
                **overrides,
            )

        return build
