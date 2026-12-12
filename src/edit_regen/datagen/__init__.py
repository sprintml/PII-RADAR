"""Data creation for ReGen: synthetic profiles, template datasets and filled stories.

Migrated from bartekmarek's ``pii_masker`` (github.com/sprintml/pii_masker, branch ``refactor-common``,
commit 0cecc09). Subpackages keep their ``pii_masker/src/<name>`` names and relative imports; absolute
``src.<name>`` imports became ``src.edit_regen.datagen.<name>``. Command-line entry points live in
``src/edit_regen/datagen/commands/`` and run as ``python -m src.edit_regen.datagen.commands.<name>``.
"""
