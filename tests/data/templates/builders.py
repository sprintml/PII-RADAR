"""Plain-function builders for the template tests: spans, planned templates, parquet corpora."""

import random

import pyarrow as pa
import pyarrow.parquet as pq

from src.edit_regen.data.templates.insertion import insert_ip_slot
from src.edit_regen.data.templates.planning import plan_template

POOL_COLUMNS = ("profile_id", "region", "sex", "given_name", "last_name", "email",
                "date_of_birth", "age", "city", "state", "postcode", "country", "address",
                "national_id", "tax_id", "passport", "driver_license", "credit_card_number",
                "card_expiry", "cvv", "phone_number", "ip_address")
# Real subdivisions, so the state shortening has something to shorten.
BR_STATES = ("Bahia", "Minas Gerais", "Sao Paulo", "Parana")

# A Brazilian pool profile whose address states the pool's five parts.
BR_PROFILE = dict(
    profile_id="pr_0001", region="BR", given_name="Ana", last_name="Souza",
    address="Alameda Lagoa Real, 217, 46425-000, Lagoa Real, Brazil",
    city="Lagoa Real", state="Bahia", postcode="46425-000", country="Brazil",
    date_of_birth="1980-05-17", sex="female", age="45",
)

TEMPLATE_SCHEMA = pa.schema([
    pa.field("source", pa.string()), pa.field("source_id", pa.string()),
    pa.field("row_idx", pa.int64()), pa.field("language", pa.string()),
    pa.field("script", pa.string()), pa.field("template", pa.string()),
    pa.field("spans", pa.list_(pa.struct([
        pa.field("start", pa.int32()), pa.field("end", pa.int32()),
        pa.field("type", pa.string()), pa.field("source_label", pa.string()),
        pa.field("value", pa.string()), pa.field("persona", pa.int16())]))),
    pa.field("kept_pii", pa.list_(pa.struct([
        pa.field("start", pa.int32()), pa.field("end", pa.int32()),
        pa.field("label", pa.string()), pa.field("value", pa.string()),
        pa.field("persona", pa.int16())]))),
    pa.field("unlocated", pa.list_(pa.struct([
        pa.field("key", pa.string()), pa.field("type", pa.string()),
        pa.field("value", pa.string())]))),
    pa.field("possible_leak", pa.bool_()), pa.field("n_masked", pa.int32()),
])


def span(start, end, type_, value, persona=1, *, label=None):
    """One annotated span of a template row."""
    return dict(start=start, end=end, type=type_, source_label=label or type_, value=value,
                persona=persona)


def kept(start, end, label, value, persona=1):
    """One kept-PII item of a template row."""
    return dict(start=start, end=end, label=label, value=value, persona=persona)


def spans_for_placeholders(template, types, values=None, personas=None):
    """One span per `<TYPE>` placeholder, found left to right in `template`."""
    spans = []
    for number, type_ in enumerate(types):
        start = template.index(f"<{type_}>", spans[-1]["end"] if spans else 0)
        spans.append(span(start, start + len(type_) + 2, type_,
                          values[number] if values else "x",
                          personas[number] if personas else 1))
    return spans


def planned(template, types, language="en"):
    """The planned text and slots of a template whose placeholders are all mapped."""
    text, slots, _ = plan_template(template, spans_for_placeholders(template, types), [],
                                   language=language)
    return text, slots


def insertions(text, slots, seeds=range(300)):
    """`insert_ip_slot` under many seeds."""
    for seed in seeds:
        yield insert_ip_slot(text, slots, rng=random.Random(seed))


def splice_edits(source_ids, edit_spans):
    """Apply every edit span to `source_ids`, giving the target token ids."""
    spliced, cursor = [], 0
    for edit in edit_spans:
        spliced.extend(source_ids[cursor:edit["source_start"]])
        spliced.extend(edit["target_ids"])
        cursor = edit["source_end"]
    spliced.extend(source_ids[cursor:])
    return spliced


def row_by_document(dataset, document_id):
    """The dataset row of one document id."""
    return next(row for row in (dataset[index] for index in range(len(dataset)))
                if row["document_id"] == document_id)


def rows_by_document(dataset, count=None):
    """Every row of a dataset (or its first `count`), keyed by document id."""
    return {row["document_id"]: row
            for row in (dataset[index] for index in range(count or len(dataset)))}


def span_text(row, span_, side):
    """The text a char span covers on the `source` or `target` side of a row."""
    return row[f"{side}_text"][span_[f"{side}_start"]:span_[f"{side}_end"]]


def pool_profile(subset, index):
    """One fixture pool row of the `profiles` or `mockaroo_profiles` subset."""
    city, country, postcode = f"City{index}", f"Country{index}", f"{10000 + index}"
    ours = subset == "profiles"
    # The `profiles` subset states the whole address the pool writes; mockaroo
    # states `number street` and no tail at all.
    address = (f"Rua {index}, {index + 1}, {postcode}, {city}, {country}"
               if ours else f"{index + 1} Street {index}")
    return dict(
        profile_id=f"{subset[:2]}_{index:04d}", region="BR" if ours else "XX",
        sex=("male", "female", "non-binary")[index % 3],
        given_name=f"Given{index}", last_name=f"Last{index}", email=f"user{index}@example.org",
        date_of_birth=f"1980-01-{index % 28 + 1:02d}", age=str(20 + index), city=city,
        state=(BR_STATES[index % len(BR_STATES)] if ours
               else None if index % 2 else f"State{index}"),
        postcode=None if not ours and index % 2 else postcode, country=country,
        address=address, national_id=f"NID{index:06d}", tax_id=f"TAX{index:06d}",
        passport=f"P{index:07d}", driver_license=f"DL{index:06d}",
        credit_card_number=f"4000{index:012d}", card_expiry="01/30", cvv="123",
        phone_number=f"+1 555 {index:04d}", ip_address=f"10.0.0.{index % 250}",
    )


def write_pool(root, subset, count):
    """Write `count` pool rows of one subset as two parquet shards."""
    rows = [pool_profile(subset, index) for index in range(count)]
    table = pa.Table.from_pylist(
        rows, schema=pa.schema([pa.field(name, pa.string()) for name in POOL_COLUMNS]))
    directory = root / subset / "parquet"
    directory.mkdir(parents=True)
    pq.write_table(table.slice(0, count // 2), directory / "part-00000.parquet")
    pq.write_table(table.slice(count // 2), directory / "part-00001.parquet")


def write_templates(root, source, rows):
    """Write template rows as one source's parquet shard."""
    directory = root / source / "parquet"
    directory.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=TEMPLATE_SCHEMA),
                   directory / "part-00000.parquet")


def template_row(source, idx, template, spans, kept_pii=(), language="en", leak=False):
    """One template row as the shards store it."""
    return dict(source=source, source_id=f"{source}{idx}", row_idx=idx, language=language,
                script="Latn", template=template, spans=spans, kept_pii=list(kept_pii),
                unlocated=[], possible_leak=leak, n_masked=len(spans))


def template_rows():
    """Six openpii rows: a registration form, a long document, and four edge cases."""
    form = ("Registration\nName: <FULL_NAME>\nDate of Birth: <DATE>\nAge: 46\nSex: F\n"
            "Address: <ADDRESS_BUILDINGNUM> <ADDRESS_STREET>, <ADDRESS_CITY> "
            "<ADDRESS_ZIPCODE>\nState: <ADDRESS_STATE>\nEmail: <EMAIL>\n"
            "Referee: <FULL_NAME>\n")
    form_types = ["FULL_NAME", "DATE", "ADDRESS_BUILDINGNUM", "ADDRESS_STREET", "ADDRESS_CITY",
                  "ADDRESS_ZIPCODE", "ADDRESS_STATE", "EMAIL", "FULL_NAME"]
    form_spans = spans_for_placeholders(
        form, form_types,
        values=["Ann Lee", "1/2/1980", "12", "High St", "Leeds", "LS1", "West Yorkshire",
                "ann@x.org", "Bob Roy"],
        personas=[1] * 8 + [2])
    age, sex = form.index("46"), form.index("Sex: F") + 5
    form_kept = [kept(age, age + 2, "AGE", "46"), kept(sex, sex + 1, "SEX", "F")]

    long_body = "Notes: " + ("The quick brown fox jumps over the lazy dog. " * 300)
    long_template = long_body + "Contact <FULL_NAME> at <PHONE>."
    long_spans = spans_for_placeholders(long_template, ["FULL_NAME", "PHONE"],
                                        values=["Ann Lee", "555"])
    return [
        template_row("openpii", 0, form, form_spans, form_kept),
        # Long document, rendered whole.
        template_row("openpii", 1, long_template, long_spans),
        # A document annotating nobody but a third party is still an edit here.
        template_row("openpii", 2, "Referral from Dr <FULL_NAME>.",
                     [span(17, 28, "FULL_NAME", "Bob Roy", 0)]),
        # No mapped PII at all: skipped. Wrong language / leak flag: filtered out.
        template_row("openpii", 3, "Seen at <TIME>.", [span(8, 14, "TIME", "14:05")]),
        template_row("openpii", 4, "Nom: <FULL_NAME>", [span(5, 16, "FULL_NAME", "Jean")],
                     language="fr"),
        template_row("openpii", 5, "Name: <FULL_NAME>", [span(6, 17, "FULL_NAME", "Ann Lee")],
                     leak=True),
    ]


def person_twins():
    """Multiperson twins of the fixture rows: the form as two persons, plus a five-person row."""
    rows = {row["row_idx"]: dict(row) for row in template_rows()}
    form = rows[0]
    # The referee is the second person; everything else is the first's.
    form["spans"] = [dict(item, persona=2 if item["value"] == "Bob Roy" else 1)
                     for item in form["spans"]]
    form["kept_pii"] = [dict(item, persona=1) for item in form["kept_pii"]]
    form["persons"] = 2
    template = "; ".join("<FULL_NAME> (<PHONE>)" for _ in range(5)) + "."
    types = ["FULL_NAME", "PHONE"] * 5
    five = template_row(
        "openpii", 6, template,
        spans_for_placeholders(
            template, types,
            values=[value for person in range(1, 6)
                    for value in (f"Name {person}", f"555-000{person}")],
            personas=[person for person in range(1, 6) for _ in range(2)]))
    five["persons"] = 5
    return [form, five]
