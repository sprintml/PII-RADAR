"""Adding an IP-address slot to a planned template, next to the PII it already has.

The corpora barely annotate IP addresses -- 17 in OpenPII's 1.31M documents and
4,712 in Privasis-Zero's 1.29M, against 1.82M phone numbers -- so the mixture
teaches the gate almost nothing about them. `--insert-ip` gives every document
one more slot of type ``ip_address``, placed where the template already writes
PII, before any profile is drawn: the slot is then rendered from the source and
the target profile like every other, so it is an edit like every other.

Where it goes is read off one slot of the plan, drawn uniformly:

* a *line* insertion when that slot is the value of a ``Label: value`` line --
  a form field, a Markdown table cell, a JSON or YAML key -- copies the line
  with its label swapped for an IP label in the same casing convention
  (``Email:`` -> ``IP address:``, ``"email":`` -> ``"ip_address":``) and puts
  it on the line before, so a trailing comma or cell bar stays where it was;
* an *inline* insertion otherwise, right after the slot (``<PHONE> (IP:
  <IP_ADDRESS>)``), for prose and every layout the line reading refuses.

The label is the document's own language's word for an IP address half the
time and the bare ``IP`` the rest, which every language writes.
"""

from __future__ import annotations

import random
import re
from collections.abc import Sequence
from dataclasses import replace

from ..contracts import PII_TAXONOMY_FIELDS
from .planning import Slot

IP_FIELD = PII_TAXONOMY_FIELDS["IP_ADDRESS"]
# What the filled template holds where the slot is; replaced by both profiles'
# values at render time, so it never reaches a row.
IP_PLACEHOLDER = "<IP_ADDRESS>"
# One label per OpenPII language; a row in any other language writes `IP`.
IP_LABELS: dict[str, str] = {
    "en": "IP address", "de": "IP-Adresse", "fr": "adresse IP", "es": "dirección IP",
    "pt": "endereço IP", "it": "indirizzo IP", "nl": "IP-adres", "da": "IP-adresse",
    "sv": "IP-adress", "fi": "IP-osoite", "et": "IP-aadress", "lv": "IP adrese",
    "lt": "IP adresas", "pl": "adres IP", "cs": "IP adresa", "sk": "IP adresa",
    "sl": "naslov IP", "hr": "IP adresa", "sr": "IP adresa", "bg": "IP адрес",
    "ro": "adresă IP", "hu": "IP-cím", "el": "διεύθυνση IP", "id": "alamat IP",
    "ms": "alamat IP", "tl": "IP address", "vi": "địa chỉ IP", "ja": "IPアドレス",
    "ko": "IP 주소", "zh": "IP地址",
}
BARE_IP_LABEL = "IP"
LOCALIZED_LABEL_SHARE = 0.5
# Of the anchors a line insertion could copy, the share that are copied; the
# rest go inline, so a form still shows the inline shape now and then.
LINE_INSERTION_SHARE = 0.8
# `{label}` and `{ip}` are filled in; every form keeps the slot off a comma so
# a CSV cell stays one cell.
INLINE_FORMS = (" ({label}: {ip})", " [{label}: {ip}]", " / {label}: {ip}",
                " ({label} {ip})", " – {label}: {ip}")
# A copied line's label: markup, then a label of at most 40 characters that
# starts with a letter, then a separator, with nothing but markup around it.
LABEL_LINE = re.compile(
    r"^(?P<lead>[\s>*#\-•|`\"'_\[]*)"
    r"(?P<label>(?=[^\W\d_])[^:：=|\n\"*`]{1,40}?)"
    r"(?P<sep>[\"'*_`\]\s]*[:：=|][\"'*_`\s]*)$"
)
MAX_LINE_SUFFIX = 12


def _key_label(label: str, *, quoted: bool) -> str | None:
    """The IP key in the naming convention of a machine-written key, if it is one.

    A quoted lowercase word (`"email":`) is a key too; unquoted it is a form
    label written in lower case.
    """
    if re.fullmatch(r"[a-z0-9]+(?:_[a-z0-9]+)+", label) or (
            quoted and re.fullmatch(r"[a-z][a-z0-9]*", label)):
        return "ip_address"
    if re.fullmatch(r"[A-Z0-9]+(?:_[A-Z0-9]+)+", label):
        return "IP_ADDRESS"
    if re.fullmatch(r"[a-z]+(?:[A-Z][a-z0-9]*)+", label):
        return "ipAddress"
    return None


def _recase(label: str, like: str) -> str:
    if like.isupper() and len(like) > 1:
        return label.upper()
    if like[:1].isupper():
        return label[:1].upper() + label[1:]
    if like[:1].islower() and not label[:2].isupper():
        return label[:1].lower() + label[1:]
    return label


def ip_label(rng: random.Random, language: str | None) -> str:
    """The word a document of this language writes before an IP address."""
    localized = IP_LABELS.get(str(language or "").lower())
    return localized if localized and rng.random() < LOCALIZED_LABEL_SHARE else BARE_IP_LABEL


def _line_insertion(text: str, slots: Sequence[Slot], anchor: Slot,
                    label: str) -> tuple[int, str, int] | None:
    """``(position, inserted text, slot offset in it)`` for a copied line, or ``None``."""
    line_start = text.rfind("\n", 0, anchor.start) + 1
    newline = text.find("\n", anchor.end)
    line_end = len(text) if newline == -1 else newline
    if "\n" in text[anchor.start:anchor.end]:
        return None
    # The line is copied, so it may hold no other slot (its placeholder would be
    # copied as text) and no slot may run into it from the line above.
    if any(slot is not anchor and slot.start < line_end and slot.end > line_start
           for slot in slots):
        return None
    suffix = text[anchor.end:line_end]
    if len(suffix) > MAX_LINE_SUFFIX or any(char.isalnum() for char in suffix):
        return None
    match = LABEL_LINE.match(text[line_start:anchor.start])
    if match is None:
        return None
    original = match["label"].strip()
    quoted = '"' in match["sep"]
    new_label = _key_label(original, quoted=quoted) or _recase(label, original)
    if quoted and not suffix.rstrip().endswith(","):
        # A JSON value copied before the object's last member needs the comma
        # the last member does not have.
        suffix = suffix.rstrip() + ","
    head = f"{match['lead']}{new_label}{match['sep']}"
    return line_start, f"{head}{IP_PLACEHOLDER}{suffix}\n", len(head)


def insert_ip_slot(text: str, slots: Sequence[Slot], *, rng: random.Random,
                   language: str | None) -> tuple[str, list[Slot], str]:
    """Add one ``ip_address`` slot beside a randomly drawn slot of the plan.

    Returns the new text, every slot in its new coordinates (the IP slot among
    them, in document order) and ``"line"`` or ``"inline"`` for the manifest.
    ``slots`` must be non-empty: the insertion is placed relative to one.
    """
    if not slots:
        raise ValueError("an IP slot is placed next to an existing slot; the plan has none")
    anchor = slots[rng.randrange(len(slots))]
    label = ip_label(rng, language)
    line = _line_insertion(text, slots, anchor, label) if rng.random() < LINE_INSERTION_SHARE \
        else None
    if line is not None:
        position, inserted, offset = line
        mode = "line"
    else:
        form = INLINE_FORMS[rng.randrange(len(INLINE_FORMS))]
        head, _, tail = form.partition("{ip}")
        head = head.format(label=label)
        position, inserted, offset = anchor.end, f"{head}{IP_PLACEHOLDER}{tail}", len(head)
        mode = "inline"
    shift = len(inserted)
    moved = [replace(slot, start=slot.start + shift, end=slot.end + shift)
             if slot.start >= position else slot for slot in slots]
    ip_start = position + offset
    ip_slot = Slot(ip_start, ip_start + len(IP_PLACEHOLDER), IP_FIELD, "")
    new_slots = sorted([*moved, ip_slot], key=lambda slot: (slot.start, slot.end))
    return text[:position] + inserted + text[position:], new_slots, mode


__all__ = [
    "BARE_IP_LABEL",
    "INLINE_FORMS",
    "IP_FIELD",
    "IP_LABELS",
    "IP_PLACEHOLDER",
    "LINE_INSERTION_SHARE",
    "LOCALIZED_LABEL_SHARE",
    "insert_ip_slot",
    "ip_label",
]
