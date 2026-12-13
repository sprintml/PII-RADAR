"""Contact profiles and the filled-story corpora built from them, plus the OpenPII / Privasis-Zero helpers they share.

- contact-profile sets: `contact_profiles` (schema, I/O, validation), one `<source>_contact_profiles` builder per
  identity source (openpii, privasis, nemotron, mockaroo), all cleaned by `cleaning`;
- story filling (`story_fill`) and the ground truth scrubbed stories are judged against (`profile_values`), from which
  the training metadata of maskers (`training_metadata`) and rewriters (`rewriter_metadata`) is built;
- `validate`: re-checks a persona <-> document corpus on disk;
- `privasis`, `spans`, `privacy_mask`: the row parsing, splicing and mask validation `datagen.templates` builds on.
"""
