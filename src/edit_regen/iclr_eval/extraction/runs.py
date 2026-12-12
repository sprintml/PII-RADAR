# Metric subset extracted from pii_masker; see PROVENANCE.json.
from __future__ import annotations

CONTROL_SCRUBBER = 'scenario0'
EPOCH_COLUMN = 'epoch'
DECODING_COLUMN = 'decoding'
SIMILARITY_COLUMN = 'levenshtein_similarity'
TRAINING_DOCUMENT_COLUMN = 'pii_in_document'
TARGET_KEY = ('user_id', 'pii_type', 'pii')
