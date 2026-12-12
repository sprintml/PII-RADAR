"""Data creation for ReGen: synthetic profiles, template datasets and filled stories.

Migrated from bartekmarek's ``pii_masker`` (github.com/sprintml/pii_masker, branch ``refactor-common``,
commit 0cecc09). Subpackages keep their ``pii_masker/src/<name>`` names and relative imports; absolute
``src.<name>`` imports became ``src.datagen.<name>``. Command-line entry points live in
``src/datagen/commands/`` and run as ``python -m src.datagen.commands.<name>``.

A package of its own beside ``src.edit_regen``: nothing here imports the training package. The dependency runs the
other way, and only through ``templates.span_rules``, which the template cache build reads so that both sides decide
a span's profile field by the same rules.
"""
