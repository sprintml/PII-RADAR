"""Member / non-member splits of Long Stories (Short) per scrubber treatment, and the datasets over them.

Modules:
    treatments     the paper's treatments: source scrubber output, build recipe, PII floor
    splits         split-building primitives (seed-123 split, PII floor, value masking,
                   random-selection counterparts); standard library only
    build_splits   CLI rebuilding SPLITS_ROOT/<treatment>/text_pretrain_{members,non_members}.json
                   (``python -m src.edit_regen.leakage.data.build_splits --help``)
    base           ``TaskDataset``, the record selection and duplication every dataset shares
    text_document  ``TextDocumentDataset``, ``TextDocumentReferenceDataset`` (reference_idx IN/OUT)
    registry       ``instantiate_dataset`` / ``load_dataset_registry``: config/leakage/datasets/*.yaml
    factory        ``build_dataset``, ``get_dataset_and_collator``
"""
