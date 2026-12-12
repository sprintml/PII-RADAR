"""Data creation for ReGen: synthetic profiles, template datasets and filled stories.

Command-line entry points live in ``src/datagen/commands/`` and run as ``python -m src.datagen.commands.<name>``.

A package of its own beside ``src.edit_regen``: nothing here imports the training package. The dependency runs the
other way, and only through ``templates.span_rules``, which the template cache build reads so that both sides decide
a span's profile field by the same rules.
"""
