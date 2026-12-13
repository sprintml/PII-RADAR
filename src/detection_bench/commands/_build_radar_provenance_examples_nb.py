"""Build notebooks/radar_provenance_examples.ipynb: what PII-RADAR writes when it does not copy its profile.

    uv run python -m src.detection_bench.commands._build_radar_provenance_examples_nb

The cells live here (`CELLS`); edit them here, not in the notebook. The notebook reads the outputs of
`benchmark_shape_eval.ipynb` and PII-RADAR's scrubbed files; the cards are drawn by `src/detection_bench/benchmarks/provenance_examples.py`.
"""

import json
from pathlib import Path

TARGET = Path(__file__).resolve().parents[3] / "notebooks/radar_provenance_examples.ipynb"

INTRO = """# What PII-RADAR writes when it does not copy its profile

Examples for the red class of the conditioning check in `benchmark_shape_eval.ipynb` ("Does PII-RADAR write its profile's
values"). These are PII-RADAR's (`pii_radar`) replaced spans whose surrogate is neither the document's profile
value -- as written, reformatted or as a near copy -- nor another of its fields. That notebook's section "Where the
values not from the profile come from" sorts them into nine classes (`src/detection_bench/benchmarks/radar_provenance.py`). This one
shows what each class looks like in the documents, then how much of the original stays in the output per PII type
(the spans PII-RADAR left as they were and the replaced spans that repeat the original), then a few whole documents.

**A card** is one replaced span, its left border in the colour of its class family:

- the header names the benchmark, the kind with the benchmark's own label for it, the class, and how PII-RADAR's edit
  lined up with the gold span (from its `radar_replacements` ledger);
- the left panel is the original text with the gold span highlighted; the right panel is PII-RADAR's output with what the
  eval read as the surrogate highlighted. It is located the way the eval located it: the anchor capture around the
  gold span, else where the ledger's replacement was written;
- *PII-RADAR's edit* lists the ledger pairs whose original overlaps the gold value;
- *Pieces* tiles the surrogate's letters and digits (case and Latin diacritics folded) by the longest pieces of three
  or more characters it shares with the profile value (blue), another profile field (purple) or the original
  (orange), each piece with the field it comes from. Grey runs come from none of them. A surrogate too short for a
  piece says what it is part or code of;
- *Profile* is the profile PII-RADAR was given for the document: the kind's own fields underlined, the fields a piece comes
  from highlighted.

The classes are heuristic, a reading aid for the conditioning figure rather than a metric. The sampling is seeded
(`SEED`): each section draws one span per (benchmark, kind) cell in turn, the largest cells first, so a class is not
shown through names alone.

**Inputs**, written by `benchmark_shape_eval.ipynb` (rerun it first when the eval changes):

- `outputs/detection_bench/radar_conditioning/radar_provenance_pii_radar_spans.csv`: the spans not from the profile, with their
  class;
- `radar_conditioning_pii_radar_span_matches.csv`: every replaced span the check reads;
- PII-RADAR's scrubbed files, `data/detection_bench/scrubbed/<benchmark>/documents.pii_radar.jsonl`, read a record at a time;
- for the section on the original, the replaced-span caches (`replaced_spans`) and the span-eval caches of
  `pii_radar` (`data/detection_bench/eval/benchmarks/<benchmark>.pii_radar.json`).

Execute: `NOTEBOOK=notebooks/radar_provenance_examples.ipynb sbatch -c 2 --mem=16G --time=00:30:00
bash_scripts/detection_bench/run_benchmark_eval_nb.sbatch`; rebuild with `uv run python -m src.detection_bench.commands._build_radar_provenance_examples_nb`."""

CONFIG = """from pathlib import Path

import pandas as pd
from IPython.display import HTML, Image, display

from src.detection_bench.benchmarks import provenance_examples as ex
from src.detection_bench.benchmarks import radar_conditioning as rc
from src.detection_bench.benchmarks import radar_provenance as rp
from src.detection_bench.common.paths import OUTPUTS_DIR

SCRUBBER = 'pii_radar'
OUT = OUTPUTS_DIR / 'radar_conditioning'
SEED = 0  # another seed draws other examples
PER_SECTION = 5
pd.set_option('display.width', 250)
pd.set_option('display.max_colwidth', 80)
pd.set_option('display.max_rows', 200)

red = ex.read_span_table(OUT / f'radar_provenance_{SCRUBBER}_spans.csv')
records = {}  # (benchmark, record_id) -> scrubbed record, read as the sections ask for them


def show(rows, n=PER_SECTION, seed=SEED, by=ex.CELL):
    \"\"\"A line on `rows`, then the cards of `n` of them, spread over their `by` cells.\"\"\"
    picked = ex.pick(rows, n=n, seed=seed, by=by)
    records.update(ex.read_records(ex.keys(picked) - records.keys(), scrubber=SCRUBBER))
    display(HTML(ex.summary_html(rows, total=len(red), by=by) + ex.cards_html(picked, records)))


print(f'{len(red):,} replaced spans not from the profile in {red.benchmark.nunique()} benchmarks')"""

OVERVIEW_MD = """## The breakdown

The figures and tables of `benchmark_shape_eval.ipynb`, read back from its outputs. Each column is as tall as the red
segment of the conditioning figure and is split into the class families. The tables give the nine classes in % of
the spans not from the profile, and the last one compares PII-RADAR's edit for those spans with every other replaced
span."""

OVERVIEW = """for figure in ('bars', 'benchmark_bars'):
    display(Image(filename=str(OUT / f'radar_provenance_{SCRUBBER}_{figure}.png'), width=900))
for table, name in (('by_kind', rc.kind_name), ('by_benchmark', rc.benchmark_name)):
    display(rp.cells(pd.read_csv(OUT / f'radar_provenance_{SCRUBBER}_{table}.csv', index_col=0), name=name))
display(pd.read_csv(OUT / f'radar_provenance_{SCRUBBER}_edits.csv', index_col=0).round(3))"""

WHOLE_MD = """### Is the whole original value in the surrogate?

The family *Part of the original kept* holds part of the original, not the original value. The table counts, per
class, the spans whose surrogate holds the whole original value (`rp.whole_original_table`): as written, letter for
letter (`whole_original`), and in its letters and digits alone, case, Latin diacritics and punctuation folded
(`whole_original_folded`), which also finds a whole number with a digit added after its plus or a separator dropped.
An original of fewer than three letters and digits is left out: `CA` inside `CAL` is chance. Only a handful do,
nearly all in *Part of the original, edited*: PII-RADAR added a character in front of an untouched value or junk behind
it. The cards show the spans that hold the original as written; the table under them lists those found in its
letters and digits alone. The whole original stands in the output mostly where PII-RADAR did not replace the span at
all, which the section *Original text left in the output* counts."""

WHOLE = """whole = rp.whole_original(red)
folded = rp.whole_original(red, folded=True)
display(rp.whole_original_table(red).round(4))
show(red[whole], n=8, by=['label', 'benchmark'])
display(
    red.loc[folded & ~whole, ['benchmark', 'label', 'gold', 'surrogate', 'provenance', 'edit']]
    .assign(
        provenance=lambda frame: frame.provenance.map(rp.CLASS_NAMES),
        edit=lambda frame: frame.edit.map(rp.EDIT_NAMES),
    )
    .reset_index(drop=True)
)"""

CLASSES_MD = """## The classes

One section per class, in the order of the table. Each opens with the class's size and its largest
(benchmark, kind) cells."""

# (constant in `radar_provenance`, its name there, what the class is)
CLASS_SECTIONS = (
    (
        "PIECE_OF_VALUE",
        "Piece of the profile value",
        """A piece of the profile value and nothing else: PII-RADAR's CTC decoder stopped at a token boundary (`Anders` for
`Andersson`, `Peg` for `Peggie`), or kept one part of a name.""",
    ),
    (
        "REPEATED",
        "Profile value, repeated",
        """The whole profile value, the rest of the surrogate being that value again or pieces of it
(`Vanessa Vanessa Iadanza`, `Linköping, Linköping`): the decoder wrote the copy twice.""",
    ),
    (
        "GARBLED",
        "Profile value, garbled",
        """Mostly the profile's characters, edited past the near-copy distance of 0.3, or the whole value beside text no
source explains. A date lands here when it keeps the profile's year but not its day or month: the check allows no
near copies of dates.""",
    ),
    (
        "WITH_OTHER_FIELDS",
        "Profile value + other fields",
        """The whole profile value beside other fields of the profile (`Brøndbyvester, Central Jutland, Denmark` in a
city slot): PII-RADAR's edit was wider than the gold span, or it wrote the neighbouring fields into the slot.""",
    ),
    (
        "OTHER_FIELD_PIECE",
        "Piece or code of another field",
        """A piece, code or initials of another profile field. Mostly the state's code (`CL` for Castilla - Leon) or the
ISO region in a slot Nemotron-PII labels CITY but annotates as a state or a county, and pieces of other identifiers
in ID slots.""",
    ),
    (
        "WITH_ORIGINAL",
        "Profile value + part of the original",
        """The profile value mixed with part of the original (`Sante Breitner` for `Helga Breitner`): PII-RADAR rewrote part
of the gold span and kept the rest, a partial leak the value track does not count. What stays is part of the
original, not the whole value.""",
    ),
    (
        "ORIGINAL_EDITED",
        "Part of the original, edited",
        """Mostly the original's characters, cut short or lightly edited (`1. Januar 1955` for `11. Januar 1955`, `B本美咲`
for `山本美咲`): the edit covered a small part of the span. A handful hold the whole original with a character added in
front or junk behind (`35234 7890 1234 5678` for `5234 7890 1234 5678`), as the check after the breakdown counts.""",
    ),
    (
        "NO_SUCH_FIELD",
        "Profile has no such field",
        """The profile has no field for the kind, so there was nothing to copy and PII-RADAR made a value up (`82` for a
postcode). About a quarter of the profiles have no postcode.""",
    ),
    (
        "UNTRACED",
        "Not traceable",
        "No source explains most of the characters: single letters, broken bytes, heavy garbling.",
    ),
)

CLOSER_MD = """## Closer looks

The cells behind the largest parts of the red segment, and the spans just past the near-copy cut."""

# (heading, text, code)
CLOSER_SECTIONS = (
    (
        "Nemotron-PII slots labelled CITY that are states or counties",
        """Nemotron-PII's CITY merges its `city`, `state` and `county` labels, and the check reads all three against the
profile's `city`. In the state slots PII-RADAR often writes the profile's state, its code or the ISO region.""",
        """show(red[(red.benchmark == 'nemotron_test') & red.source_label.isin(['state', 'county'])],
     by=['source_label', 'provenance'])""",
    ),
    (
        "Edits inside the gold span: original digits survive",
        """When PII-RADAR's ledger pair lies inside the gold span, the rest of the original stays in the text. That happens
to about a fifth of the spans not from the profile and to 1 % of the others; phones and cards show it best.""",
        "show(red[(red.edit == rp.EDIT_INSIDE) & red.label.isin(['PHONE', 'CREDIT_CARD'])], by=['label', 'benchmark'])",
    ),
    (
        "Dates with the profile's year",
        "Most red dates keep the profile's year with another day or month: a lossy copy of the date.",
        "show(red[(red.label == 'DOB') & (red.provenance == rp.GARBLED)], by=['benchmark'])",
    ),
    (
        "Postcodes the profile does not have",
        "Most red postcodes come from a profile without a postcode.",
        "show(red[(red.label == 'ZIPCODE') & (red.provenance == rp.NO_SUCH_FIELD)], by=['benchmark'])",
    ),
    (
        "Just past the near-copy cut",
        "Spans within (0.3, 0.4] of the profile value: one or two edits more than a near copy allows.",
        "show(red[red.own_profile_distance.gt(0.3) & red.own_profile_distance.le(0.4)], by=['label', 'benchmark'])",
    ),
    (
        "REDACT full names",
        "REDACT's `Full_Name` spans are the largest single cell of the red segment.",
        "show(red[(red.benchmark == 'redact_full') & (red.source_label == 'Full_Name')], by=['provenance'])",
    ),
)

ORIGINAL_MD = """## Original text left in the output, per PII type

The red segment is only part of where the original survives. This section reads every gold span of the kinds PII-RADAR
claims, ADDRESS and BUILDING_NUMBER included (the conditioning check leaves those out), and asks two things:

- **Left as it was**: PII-RADAR did not replace the span, so the original stands in the output unmodified. This is the
  span eval's `kept`, the value track's leak; the conditioning figure never sees these spans, as it reads replaced
  spans only.
- **Replaced, original text verbatim**: the surrogate repeats part of the original unmodified. The share is that of
  the original's letters and digits the surrogate repeats in pieces of three or more characters (case and Latin
  diacritics folded): all of it, half of it or more, or less than half. *All of it* counts every letter and digit,
  in pieces that may be reordered or reformatted, so it is wider than the whole value as written. *Chance* reads the
  same surrogate against the original of a span of the same kind and benchmark in another document, since short
  pieces recur by chance, digits most of all.

The figure draws the spans left as they were and the replaced spans that repeat half of the original or more, with
the chance level as a tick; less than half of the original is mostly at chance (a shared mail domain, three digits in
common), so only the table carries it. The table's last column adds up the two serious cases: the share of the gold
spans whose output still holds the whole original or half of it or more (`src/detection_bench/benchmarks/original_copies.py`)."""

ORIGINAL = """import matplotlib.pyplot as plt

from src.detection_bench.benchmarks import eval as bench
from src.detection_bench.benchmarks import kind_scope, original_copies, replaced_spans
from src.detection_bench.benchmarks.labels import PII_KINDS
from src.detection_bench.common.paths import split_scrubbed_stem
from src.detection_bench.common.plot_utils import setup_matplotlib

setup_matplotlib()

radar_paths = [path for path in bench.benchmark_files() if split_scrubbed_stem(path)[1] == SCRUBBER]
results = [bench.load_cached(path) for path in radar_paths]
stale = [str(path) for path, result in zip(radar_paths, results) if result is None]
if stale:
    raise RuntimeError(f'Stale span-eval caches, warm them first (bash_scripts/detection_bench/warm_benchmark_eval.sbatch): {stale}')
claimed = kind_scope.claimed_scope(SCRUBBER, PII_KINDS)
COPY_KINDS = [kind for kind in dict.fromkeys((*rc.FIELDS_BY_KIND, *PII_KINDS)) if kind in claimed]
copies = original_copies.build(replaced_spans.load_many(radar_paths, workers=2).spans, results, kinds=COPY_KINDS)
print('\\n'.join(str(path) for path in original_copies.write(copies, OUT, stem=f'radar_original_copies_{SCRUBBER}')))
display(copies.figure)
plt.close(copies.figure)
original_copies.cells(copies.table)"""

ORIGINAL_EXAMPLES_MD = """### Replaced spans that repeat the original

Two spans per kind whose surrogate repeats half of the original or more, the most of it first. The class and the
profile value come from the conditioning check where it reads the span (ADDRESS and BUILDING_NUMBER it does not)."""

ORIGINAL_EXAMPLES = """on = ['benchmark', 'record_id', 'label', 'gold', 'surrogate']
readings = red[[*on, 'own', 'profile_value', 'source_label', 'edit', 'provenance']].drop_duplicates(on)
picked = original_copies.examples(copies.frame, per_kind=2, seed=SEED).merge(readings, on=on, how='left')
records.update(ex.read_records(ex.keys(picked) - records.keys(), scrubber=SCRUBBER))
display(HTML(ex.cards_html(picked, records)))"""

FREQUENT_MD = """## The surrogates PII-RADAR writes most often

The most frequent surrogates not from the profile per kind, with their class: a value made up again and again shows
here."""

FREQUENT = """kinds = [kind for kind in rc.FIELDS_BY_KIND if kind in set(red.label)]
frequent = (
    red.groupby(['label', 'surrogate', 'provenance']).size().rename('spans').reset_index()
    .assign(label=lambda frame: pd.Categorical(frame.label, categories=kinds, ordered=True))
    .sort_values(['label', 'spans'], ascending=[True, False])
    .groupby('label', observed=True).head(5)
)
frequent.assign(provenance=frequent.provenance.map(rp.CLASS_NAMES)).set_index(['label', 'surrogate'])"""

DOCUMENTS_MD = """## Whole documents

One document per benchmark: among those short enough to read whole (2,000 characters, `ex.MAX_DOCUMENT_CHARS`), the one
whose spans not from the profile fall into the most classes. Every gold span is coloured by the check's reading of
its surrogate; hover a span for its kind, label, surrogate and class. Grey spans are not read by the check (another
kind, or a span PII-RADAR kept). The table under each document lists its spans not from the profile."""

DOCUMENTS = """DOCUMENT_BENCHMARKS = (
    'nemotron_test', 'redact_full', 'pii_masking_300k_validation', 'spy_medical', 'privasis_zero_hard',
)
matches = ex.read_span_table(OUT / f'radar_conditioning_{SCRUBBER}_span_matches.csv', columns=ex.MATCH_COLUMNS)
candidates = ex.busy_documents(red, benchmarks=DOCUMENT_BENCHMARKS)
records.update(ex.read_records(ex.keys(candidates) - records.keys(), scrubber=SCRUBBER))
for document in ex.short_documents(candidates, records):
    rows = ex.document_rows(matches, red, document)
    display(HTML(ex.document_html(records[document], document[0], rows)))
    listed = rows[rows.own == rc.UNRELATED].assign(provenance=lambda frame: frame.provenance.map(rp.CLASS_NAMES))
    display(listed[['label', 'gold', 'surrogate', 'provenance']].reset_index(drop=True))"""

EXPLORE_MD = """## Your own selection

`show` takes any filter of `red`, a number of cards, a seed and the cells to spread the cards over. The columns
include `benchmark`, `label`, `source_label`, `provenance`, `family`, `edit`, `gold`, `surrogate`, `profile_value`,
`own_profile_distance` and `language`."""

EXPLORE = (
    """show(red[(red.benchmark == 'spy_medical') & (red.label == 'PERSON_NAME')], n=3, seed=1, by=['provenance'])"""
)


def _cells() -> list[tuple[str, str]]:
    cells = [
        ("markdown", INTRO),
        ("code", CONFIG),
        ("markdown", OVERVIEW_MD),
        ("code", OVERVIEW),
        ("markdown", WHOLE_MD),
        ("code", WHOLE),
        ("markdown", CLASSES_MD),
    ]
    for constant, name, text in CLASS_SECTIONS:
        cells.append(("markdown", f"### {name}\n\n{text}"))
        cells.append(("code", f"show(red[red.provenance == rp.{constant}])"))
    cells.append(("markdown", CLOSER_MD))
    for heading, text, code in CLOSER_SECTIONS:
        cells.append(("markdown", f"### {heading}\n\n{text}"))
        cells.append(("code", code))
    cells += [
        ("markdown", ORIGINAL_MD),
        ("code", ORIGINAL),
        ("markdown", ORIGINAL_EXAMPLES_MD),
        ("code", ORIGINAL_EXAMPLES),
        ("markdown", FREQUENT_MD),
        ("code", FREQUENT),
        ("markdown", DOCUMENTS_MD),
        ("code", DOCUMENTS),
        ("markdown", EXPLORE_MD),
        ("code", EXPLORE),
    ]
    return cells


MAGIC = """%cd ..
%load_ext autoreload
%autoreload 2
"""


def build() -> dict:
    """The examples notebook as nbformat 4 JSON."""
    cells = []
    for index, (kind, source) in enumerate([("code", MAGIC), *_cells()]):
        cell = {
            "cell_type": kind,
            "id": f"examples-{index:02d}",
            "metadata": {},
            "source": source.splitlines(keepends=True),
        }
        if kind == "code":
            cell.update({"execution_count": None, "outputs": []})
        cells.append(cell)
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> None:
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    TARGET.write_text(json.dumps(build(), indent=1, ensure_ascii=False) + "\n")
    print(f"wrote {TARGET}")


if __name__ == "__main__":
    main()
