"""Placeholder templates paired with independently sampled 10M profiles.

The OpenPII and Privasis-Zero template corpora carry ``<TYPE>`` placeholders
where the upstream annotation found PII. One template becomes one training row:
the placeholders of a mapped type take the source profile's values in the input
document and the target profile's values in the target document, so each row is
a real edit with its own variable-length replacements. Every other placeholder
-- the types the 10M schema has no field for -- takes its original template
value in both documents, which is copy supervision: PII that is not the
subject's stays.

Every document is read as one person's (:mod:`~.planning`). The corpora tell
personas apart; this build does not, so the people a template distinguishes
share the source profile in the input and the target profile in the target.
A build given the multiperson templates (``persons_root``) reads them instead:
each person of a document gets a profile pair of its own, and the prefix holds
``prefix_profiles`` target profiles in person order (:mod:`~.values`).

Three things are drawn rather than copied, all per document and all applied to
both sides of the pair so a replacement always fits the span it is decoded from
(:mod:`~.values`):

* an address layout per annotated address (:mod:`~.addresses`), because the
  first cache rendered all 1.2M of its ADDRESS edits one way and scored 0.025
  on a benchmark whose addresses are mostly a bare street;
* whether the state is written short (:mod:`~.subdivisions`) and whether the
  country is written as its code, because the pool always writes ``New South
  Wales`` and ``Australia`` and the benchmarks write ``NSW`` and ``AU``;
* a birth-date layout in the document's own language (:mod:`~.dates`), because
  the profile states one rendering and a document has to be free to write
  another.

None of this is an inference-time mechanism: the final model reads a document
and writes replacements itself, with no pool, no shape table and no date
inventory. These rules shape the training targets only.

Templates are rendered whole: no excerpting, windowing or text-length cap. The
profiles are the pool's, rewritten as they are drawn
(:mod:`src.edit_regen.data.profiles.synthesis`) -- an ``ours`` street redrawn
from its region's lexicon instead of repeating the city, a share of every
subset's city redrawn from a population-weighted gazetteer, half of every
subset's ``ip_address`` rewritten as IPv6 -- but never reshaped: a profile
states the whole address the pool gave it, and the template cuts the parts it
wants out of that.
"""

from .build import (
    DEFAULT_CACHE_ROOT,
    DEFAULT_MAX_DOCUMENT_TOKENS,
    DEFAULT_PREFIX_PROFILES,
    DEFAULT_UPSAMPLE_FACTOR,
    MIXTURE_GENERATION,
    build_template_profile_cache,
    cache_directory_name,
)
from .corpus import (
    ALL_LANGUAGES,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_LANGUAGE,
    DEFAULT_PERSONS_ROOT,
    DEFAULT_RENDERS_PER_DOCUMENT,
    DEFAULT_SEED,
    DEFAULT_TEMPLATES_ROOT,
    DEFAULT_TEMPLATE_SOURCES,
    DEFAULT_VALIDATION_PERCENT,
)
from .dataset import (
    PREVIOUS_TEMPLATE_ALGORITHM,
    TEMPLATE_ALGORITHM,
    CachedTextProfileTemplateDataset,
    text_profile_arrow_schema,
)

__all__ = [
    "ALL_LANGUAGES",
    "DEFAULT_CACHE_ROOT",
    "DEFAULT_CHUNK_SIZE",
    "DEFAULT_LANGUAGE",
    "DEFAULT_MAX_DOCUMENT_TOKENS",
    "DEFAULT_PERSONS_ROOT",
    "DEFAULT_PREFIX_PROFILES",
    "DEFAULT_RENDERS_PER_DOCUMENT",
    "DEFAULT_SEED",
    "DEFAULT_TEMPLATES_ROOT",
    "DEFAULT_TEMPLATE_SOURCES",
    "DEFAULT_UPSAMPLE_FACTOR",
    "DEFAULT_VALIDATION_PERCENT",
    "MIXTURE_GENERATION",
    "PREVIOUS_TEMPLATE_ALGORITHM",
    "TEMPLATE_ALGORITHM",
    "CachedTextProfileTemplateDataset",
    "build_template_profile_cache",
    "cache_directory_name",
    "text_profile_arrow_schema",
]
