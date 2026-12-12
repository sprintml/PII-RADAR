"""Template datasets: upstream documents with a fixed list of PII types replaced by `<TYPE>` placeholders.

- `types`: the placeholder vocabulary and versions; `privasis_keys`: Privasis attribute keys -> types.
- Source adapters: `openpii`, `privasis` (with `privasis_candidates` and `spellings`), `gretel`, `privy` (with
  `privy_prepare`); `render` turns located slots into a template row.
- `value_ids` and `order_personas`: which spans hold one value, and the k-th distinct value of a field as person k.
- `dataset` (the on-disk layout), `export` (the sharded build), `variants` (the `multiperson` training variant) and
  `multi_person/` (documents of K people merged from single-person templates).
- Libraries behind the check and report commands: `check`, `compare`, `value_id_report`, `length_check`.
"""
