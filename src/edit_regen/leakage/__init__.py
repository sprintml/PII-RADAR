"""Leakage of missed PII (paper Sec. 3): target/reference LLM training on scrubbed
Long Stories (Short), InfoRMIA and greedy-extraction attacks, and the bootstrapped
leakage-gain outputs.

Subpackages:
    data      member/non-member splits per scrubber treatment and the dataset classes
    training  OLMo2 fine-tuning of target and reference models
    attacks   InfoRMIA inference and greedy extraction
    analysis  reference pickles, bootstrap, MIA leakage gain and extractability gain

Modules:
    paths            the pipeline's input, output and config roots
    reference_split  which story users each of the paired reference models trains on
"""
