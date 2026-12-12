"""Multi-person training templates: documents of K = 1-4 people, each person holding several profile fields.

PII-RADAR conditions a document on one profile, and its training folds every person of a template onto it. A K-profile
model needs documents whose people each hold several PII, and the `<TYPE>` templates have almost none (every person
with 3+ core groups: 2.0k two-person documents, 84 three-person, 35 four-person). This build makes them from the
two template sets, as a new template source `multi_person` in the same schema:

- natural: Privasis records whose every profile value has an owner (`persons.privasis_attribution`);
- hybrid: a natural two-person record joined with another one or with one or two single-person blocks;
- merged: K clean single-person templates of one language and split (`persons.single_attribution`).

Contract for the radar_train build (also in the dataset's README):

- The `persona` of every span and kept value is the person number 1..K, in the order of the persons' first name
  mention (a header line included); the prefix lists the K target profiles in that order.
- Blocks are joined by at least one blank line, so radar_train's birth-cue rule (it reads the line above a bare date)
  never reads across blocks, and no text between blocks holds a word: rule lines, and an optional header line of
  `<FULL_NAME>` (and `(<EMAIL>)`) slots that mentions every person once more, far from their block.
- `bucket` is radar_train's split bucket (`corpus.document_split`) of the document id `multi_person:<row_idx>:
  <source_id>`. It is the smallest bucket of the document's blocks (the `source_id` is salted until it is), so at any
  validation percent a document is in validation exactly when one of its blocks is.

The steps, one module each: `census` (every template's eligibility as a block), `plan` (quotas and each document's
blocks), `assemble` (blocks merged into documents), `build` (the dataset and its manifest), `check` (the contract
above), `report` (the markdown report and the evaluation set); `persons` attributes a template's values to its persons.
Work files (census, quotas, build statistics, report) live under `common.WORK_DIR`; the dataset under
`TEMPLATES_ROOT/multi_person`.
"""
