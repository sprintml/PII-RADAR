"""Story data built on top of the scrubbed filled-story corpora.

- `canaries`: the canary split of a scrubbed story corpus (the stories a rewriter failed on, kept in the clear);
- `radar_controls`, `replacement_controls`, `random_miss_controls`: the control rewrites of the Long Stories (Short)
  stories that start from PII-RADAR's output;
- `type_confusion`: which label a masking tool gives the story values PII-RADAR detected (the label shares the
  `presidio_type_errors` control copies).
"""
