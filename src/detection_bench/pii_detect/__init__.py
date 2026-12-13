"""PII scrubbing with pluggable, lazily-loaded detectors (see `registry`).

Span detectors mask detected spans with ``[MASKED_*]`` placeholders; generative scrubbers rewrite
the text (privasis_cleaner) or swap PII for surrogates (anonymizer_*). Detector modules are
imported only on request, so optional dependencies never break this package import.
"""
