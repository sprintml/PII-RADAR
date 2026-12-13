"""Generic words inside a gold span: tokens the masking track neither requires nor credits.

A mask that leaves the `Street` of `12 Oak Street`, the `de la` of `Rue de la Paix` or the `The` of `The Hague`
uncovered discloses no more than one that covers them, and a mask over them alone removes nothing. Inside gold these
tokens are scored like an ignored region (`mask_coverage.record_counts`): they are no gold token, strict coverage
never requires them, and selecting them is neither a hit nor a false positive. Outside gold nothing changes: a
selected `the` in clean text is still a false positive.

A lexical token is generic when its case-folded text (outer dots stripped, inner dots optional) is

- a function word (`FUNCTION_WORDS`: articles, prepositions, conjunctions and name particles of the benchmarks'
  Latin-script languages), inside any gold span; inside a person name only when written in lower case, so the
  particles of `Maria de la Cruz` and `Ludwig van Beethoven` are generic while the given names `An`, `Van` and `Do`
  of `Nguyen Van An` or `Do Thi Lan` are not;
- inside an address (`ADDRESS_PART_KINDS`), also a street-type word, the vocabulary the rewriter track already
  leaves out of an address's identifying units (`units.STREET_STOP_TOKENS`: Street, Avenue, Rue, Via, Avenida, ul.,
  ถนน, רחוב, ...), or the label of another address part (`ADDRESS_WORDS`): secondary-address and dwelling words
  (`Apt`, `Suite`, `Piso`, `emelet`, `Townhouse`), number and postcode labels (`n.º`, `CEP`) and directions
  (`North`, `Ost`).

Numbers, unit letters and the names of streets, places and states stay gold: they are what a mask has to cover.
"""

from __future__ import annotations

import bisect
import os
from collections.abc import Iterable, Sequence
from functools import lru_cache

from ..random_split.leak_metrics import is_name_type
from .units import STREET_STOP_TOKENS

Span = tuple[int, int]
LabelledSpan = tuple[int, int, str]

USERNAME_KIND = "USERNAME"
# Kinds that are an address or a part of one; their spans also leave street-type words and address labels out.
ADDRESS_PART_KINDS = frozenset({"ADDRESS", "STREET", "ZIPCODE", "BUILDING_NUMBER"})

FUNCTION_WORDS = frozenset(
    {
        # English
        "the", "of", "and", "at", "in", "on", "to", "for", "by", "from", "with", "an", "near",
        # French
        "le", "la", "les", "de", "des", "du", "au", "aux", "et", "en", "sur", "sous", "chez", "dans", "par",
        # Spanish
        "el", "los", "las", "del", "al", "lo", "con", "por", "para",
        # Portuguese
        "os", "as", "da", "do", "das", "dos", "em", "no", "na", "nos", "nas", "ao", "aos", "pelo", "pela",
        # Italian
        "il", "gli", "di", "dei", "degli", "dello", "della", "delle", "dal", "dalla", "nel", "nella", "sul",
        "sulla", "ed", "per",
        # German (`das` is listed with Portuguese)
        "der", "die", "dem", "den", "und", "von", "vom", "zu", "zum", "zur", "am", "im", "auf", "bei", "beim",
        # Dutch
        "het", "een", "van", "aan", "bij", "op", "te", "ten", "ter",
        # Danish, Norwegian, Swedish
        "og", "och", "på", "av", "af", "til", "till", "ved", "vid", "det",
        # Polish, Czech, Slovak
        "nad", "pod", "przy", "od", "ze", "dla", "pri",
        # Hungarian, Turkish, Finnish, Romanian
        "az", "és", "egy", "ve", "ile", "ja", "și", "din", "cu",
        # Name particles
        "dela", "bin", "ibn", "bint",
    }
)

ADDRESS_WORDS = frozenset(
    {
        # Secondary-address designators
        "apartment", "apt", "app", "appt", "appartement", "apartamento", "apartament", "apto", "unit", "suite", "ste",
        "flat", "floor", "fl", "flr", "level", "lvl", "room", "rm", "building", "bldg", "block", "blk", "tower",
        "wing", "office", "dept", "department", "basement", "bsmt", "lot", "piso", "planta", "puerta", "pta",
        "escalera", "esc", "bajo", "andar", "sala", "bloco", "conjunto", "conj", "casa", "lote", "quadra", "esq",
        "esquerdo", "dto", "direito", "izq", "izquierda", "dcha", "derecha", "étage", "etage", "bâtiment",
        "batiment", "bât", "bat", "escalier", "porte", "résidence", "residence", "interno", "int", "scala", "piano",
        "edificio", "palazzina", "wohnung", "whg", "stock", "og", "eg", "ug", "dg", "top", "tür", "stiege", "haus",
        "gebäude", "hinterhaus", "vorderhaus", "verdieping", "bus", "lgh", "lägenhet", "vån", "våning", "tr", "etg",
        "etasje", "leilighet", "lejlighed", "sal", "th", "tv", "mf", "asunto", "krs", "kerros", "emelet", "em",
        "ajtó", "lph", "lépcsőház", "fszt", "byt", "patro", "poschodie", "č", "čp", "lok", "lokal", "piętro",
        "kat", "daire", "blok", "sitesi", "кв", "квартира", "д", "корп", "корпус", "стр", "строение", "эт", "этаж",
        "оф", "офис", "подъезд", "דירה", "קומה", "כניסה", "شقة", "طابق", "الطابق", "مبنى", "عمارة", "ชั้น", "ห้อง",
        "อาคาร", "เลขที่", "फ्लैट", "मंजिल", "मकान",
        # Dwelling words
        "barracks", "bungalow", "cabin", "caravan", "chalet", "condo", "condominium", "cottage", "dorm",
        "dormitory", "duplex", "farmhouse", "house", "hut", "lodge", "loft", "maisonette", "mansion", "penthouse",
        "studio", "townhouse", "trailer", "triplex", "villa",
        # Number and postcode labels, ordinal marks (`P.O` but not `Po`, which is also a river and a street name)
        "nº", "n.º", "núm", "num", "número", "numero", "nummer", "numer", "nro", "cep", "cp", "c.p", "plz", "p.o",
        "postal", "º", "ª",
        # Directions (not `NE`, which is also Nebraska)
        "north", "south", "east", "west", "northeast", "northwest", "southeast", "southwest", "nw", "se", "sw",
        "nord", "sud", "est", "ouest", "norte", "sur", "este", "oeste", "ost", "süd",
    }
)
STREET_WORDS = frozenset(word.casefold() for word in STREET_STOP_TOKENS)
ADDRESS_GENERIC_WORDS = STREET_WORDS | ADDRESS_WORDS


def _keys(token: str) -> frozenset[str]:
    folded = token.casefold().strip(".")
    return frozenset({folded, folded.replace(".", "")})


def _names_person(label: str) -> bool:
    return is_name_type(label) and label != USERNAME_KIND


@lru_cache(maxsize=1 << 16)
def is_generic(token: str, label: str) -> bool:
    """Whether the lexical token ``token`` carries nothing identifying inside a gold span of kind ``label``."""
    keys = _keys(token)
    if label in ADDRESS_PART_KINDS and keys & ADDRESS_GENERIC_WORDS:
        return True
    if keys & FUNCTION_WORDS:
        return token.islower() if _names_person(label) else True
    return False


def generic_positions(text: str, spans: Iterable[LabelledSpan], tokens: Sequence[Span]) -> frozenset[int]:
    """The characters of the generic tokens inside the gold ``spans``, to be scored like an ignored region.

    ``tokens`` are the text's lexical tokens, sorted and disjoint. A token cut by a span border counts only the part
    inside the span. Where gold spans overlap, a character stays gold when any span covering it does not find its
    token generic.
    """
    starts = [start for start, _ in tokens]
    generic: set[int] = set()
    kept: set[int] = set()
    for start, end, label in spans:
        k = max(bisect.bisect_right(starts, start) - 1, 0)
        while k < len(tokens) and tokens[k][0] < end:
            x, y = tokens[k]
            if y > start:
                (generic if is_generic(text[x:y], label) else kept).update(range(max(x, start), min(y, end)))
            k += 1
    return frozenset(generic - kept)


# Whether the scorers apply the generic-word rule above, read from `GENERIC_WORDS_ENV` at every call (worker
# processes inherit it; set it before anything is scored):
# - `count` (default): every gold word is a gold unit. The rule of the paper's detection tables, the copy-threshold
#   sweep and the cost frontier.
# - `ignore`: generic words inside gold are scored like an ignored region (`generic_positions`). The rule of the
#   ablation and checkpoint tables.
GENERIC_WORDS_ENV = "BENCHMARK_EVAL_GENERIC_WORDS"
COUNT_GENERIC_WORDS = "count"
IGNORE_GENERIC_WORDS = "ignore"


def generic_words_policy() -> str:
    """The generic-word policy in force: `COUNT_GENERIC_WORDS` unless `GENERIC_WORDS_ENV` says otherwise."""
    policy = os.environ.get(GENERIC_WORDS_ENV, COUNT_GENERIC_WORDS)
    if policy not in (COUNT_GENERIC_WORDS, IGNORE_GENERIC_WORDS):
        raise ValueError(
            f"{GENERIC_WORDS_ENV} must be {COUNT_GENERIC_WORDS!r} or {IGNORE_GENERIC_WORDS!r}, got {policy!r}"
        )
    return policy


def scored_generic_positions(text: str, labelled: Iterable[LabelledSpan], tokens: Sequence[Span]) -> frozenset[int]:
    """The generic positions a scorer leaves out of gold: `generic_positions` under `ignore`, none under `count`."""
    if generic_words_policy() == IGNORE_GENERIC_WORDS:
        return generic_positions(text, labelled, tokens)
    return frozenset()
