"""Official short codes for the subdivisions the 10.67M pool states.

The pool writes ``state`` as a full regional name in the row's own language --
``New South Wales``, ``Bayern``, ``Provincie Noord-Brabant`` -- while the
documents a model is evaluated on write the short form a postal address uses:
``NSW``, ``BY``, ``NB``. Nothing in the name says which, so the template build
renders a drawn share of its ``state`` values through this table and leaves the
rest long (:mod:`~.addresses`).

Two shortenings live here and they are deliberately different:

* :data:`SUBDIVISION_CODES` is the *official* code, hand-pinned per region.
  It is a lookup because it has to be: ``Bayern`` is ``BY`` and ``Texas`` is
  ``TX`` for reasons no rule recovers from the letters.
* :func:`strip_subdivision_type` drops a redundant type word -- ``Provincie``,
  ``Kanton``, ``Region``, ``Voivodeship``, ``Co.`` -- which is a real short
  form wherever the pool writes one, needs no table, and is what the regions
  with no alphabetic code fall back to.

A state that neither reaches is written in full, always. The keys are the
pool's own spellings so that a coverage test can compare the table against the
column directly (``tests/data/templates/test_subdivisions.py``); they are matched
accent-folded and case-folded, so a re-export that drops the diacritics from
``Île-de-France`` or writes ``Sao Paulo`` for ``São Paulo`` still matches.
"""

from __future__ import annotations

import re
import unicodedata

# Written against the 394 distinct `state` values the pool's 7,704,305
# state-stating rows carry across 30 regions. The regions left out -- NO, PT,
# TR, DK, CH, FR's pre-2016 regions and the single-value overseas departments --
# have no short alphabetic code in common use; they shorten through
# `strip_subdivision_type` where they carry a type word and stay long otherwise.
SUBDIVISION_CODES: dict[str, dict[str, str]] = {
    "US": {
        "Alabama": "AL", "Alaska": "AK", "Arizona": "AZ", "Arkansas": "AR",
        "California": "CA", "Colorado": "CO", "Connecticut": "CT",
        "Delaware": "DE", "District of Columbia": "DC", "Florida": "FL",
        "Georgia": "GA", "Hawaii": "HI", "Idaho": "ID", "Illinois": "IL",
        "Indiana": "IN", "Iowa": "IA", "Kansas": "KS", "Kentucky": "KY",
        "Louisiana": "LA", "Maryland": "MD", "Massachusetts": "MA",
        "Michigan": "MI", "Minnesota": "MN", "Mississippi": "MS",
        "Missouri": "MO", "Montana": "MT", "Nebraska": "NE", "Nevada": "NV",
        "New Jersey": "NJ", "New Mexico": "NM", "New York": "NY",
        "North Carolina": "NC", "North Dakota": "ND", "Ohio": "OH",
        "Oklahoma": "OK", "Oregon": "OR", "Pennsylvania": "PA",
        "Rhode Island": "RI", "South Carolina": "SC", "South Dakota": "SD",
        "Tennessee": "TN", "Texas": "TX", "Utah": "UT", "Virginia": "VA",
        "Washington": "WA", "West Virginia": "WV", "Wisconsin": "WI",
        "Wyoming": "WY",
    },
    "CA": {
        "Alberta": "AB", "British Columbia": "BC", "Manitoba": "MB",
        "New Brunswick": "NB", "Nouveau-Brunswick": "NB",
        "Newfoundland and Labrador": "NL", "Northwest Territories": "NT",
        "Nova Scotia": "NS", "Nunavut": "NU", "Ontario": "ON",
        "Prince Edward Island": "PE", "Québec": "QC", "Saskatchewan": "SK",
        "Yukon Territory": "YT",
    },
    "AU": {
        "New South Wales": "NSW", "Queensland": "QLD", "South Australia": "SA",
        "Tasmania": "TAS", "Victoria": "VIC", "Western Australia": "WA",
    },
    "GB": {
        "England": "ENG", "Northern Ireland": "NIR", "Scotland": "SCT",
        "Wales": "WLS",
    },
    "BR": {
        "Acre": "AC", "Alagoas": "AL", "Amapa": "AP", "Amazonas": "AM",
        "Bahia": "BA", "Ceara": "CE", "Distrito Federal": "DF",
        "Espirito Santo": "ES", "Goias": "GO", "Maranhao": "MA",
        "Mato Grosso": "MT", "Mato Grosso do Sul": "MS", "Minas Gerais": "MG",
        "Para": "PA", "Paraiba": "PB", "Parana": "PR", "Pernambuco": "PE",
        "Piaui": "PI", "Rio de Janeiro": "RJ", "Rio Grande do Norte": "RN",
        "Rio Grande do Sul": "RS", "Rondonia": "RO", "Roraima": "RR",
        "Santa Catarina": "SC", "Sao Paulo": "SP", "Sergipe": "SE",
        "Tocantins": "TO",
    },
    "DE": {
        "Baden-Württemberg": "BW", "Bayern": "BY", "Bavaria": "BY",
        "Berlin": "BE", "Land Berlin": "BE", "Brandenburg": "BB",
        "Bremen": "HB", "Hamburg": "HH", "Hessen": "HE",
        "Mecklenburg-Vorpommern": "MV", "Niedersachsen": "NI",
        "Lower Saxony": "NI", "Nordrhein-Westfalen": "NW",
        "Rheinland-Pfalz": "RP", "Saarland": "SL", "Sachsen": "SN",
        "Saxony": "SN", "Sachsen-Anhalt": "ST", "Saxony-Anhalt": "ST",
        "Schleswig-Holstein": "SH", "Thüringen": "TH", "Thuringia": "TH",
    },
    "MX": {
        "Baja California": "BCN", "Campeche": "CAM", "Chiapas": "CHP",
        "Chihuahua": "CHH", "Coahuila De Zaragoza": "COA",
        "Distrito Federal": "CMX", "Durango": "DUR", "Guanajuato": "GUA",
        "Guerrero": "GRO", "Hidalgo": "HID", "Jalisco": "JAL",
        "Mexico": "MEX", "Michoacan De Ocampo": "MIC", "Morelos": "MOR",
        "Nayarit": "NAY", "Nuevo Leon": "NLE", "Oaxaca": "OAX",
        "Puebla": "PUE", "San Luis Potosi": "SLP", "Sinaloa": "SIN",
        "Sonora": "SON", "Tabasco": "TAB", "Tamaulipas": "TAM",
        "Veracruz Llave": "VER", "Yucatan": "YUC", "Zacatecas": "ZAC",
    },
    "IT": {
        "Abruzzi": "ABR", "Basilicata": "BAS", "Calabria": "CAL",
        "Campania": "CAM", "Emilia-Romagna": "EMR",
        "Friuli-Venezia Giulia": "FVG", "Lazio": "LAZ", "Liguria": "LIG",
        "Lombardia": "LOM", "Marche": "MAR", "Molise": "MOL",
        "Piemonte": "PIE", "Puglia": "PUG", "Sardegna": "SAR",
        "Sicilia": "SIC", "Toscana": "TOS", "Trentino-Alto Adige": "TAA",
        "Umbria": "UMB", "Valle D'Aosta": "VDA", "Veneto": "VEN",
    },
    "ES": {
        "Andalucia": "AN", "Aragon": "AR", "Asturias": "AS",
        "Baleares": "IB", "Canarias": "CN", "Cantabria": "CB",
        "Castilla - La Mancha": "CM", "Castilla - Leon": "CL",
        "Cataluna": "CT", "Ceuta": "CE", "Comunidad Valenciana": "VC",
        "Extremadura": "EX", "Galicia": "GA", "La Rioja": "RI",
        "Madrid": "MD", "Melilla": "ML", "Murcia": "MC", "Navarra": "NC",
        "Pais Vasco": "PV",
    },
    "SE": {
        "Blekinge": "K", "Dalarna": "W", "Gävleborg": "X", "Gotland": "I",
        "Halland": "N", "Jämtland": "Z", "Jönköping": "F", "Kalmar": "H",
        "Kronoberg": "G", "Norrbotten": "BD", "Örebro": "T",
        "Östergötland": "E", "Skåne": "M", "Södermanland": "D",
        "Stockholm": "AB", "Uppsala": "C", "Värmland": "S",
        "Västerbotten": "AC", "Västernorrland": "Y", "Västmanland": "U",
        "Västra Götaland": "O",
    },
    "PL": {
        "Greater Poland": "WP", "Kujawsko-Pomorskie": "KP",
        "Lesser Poland": "MA", "Łódź Voivodeship": "LD",
        "Lower Silesia": "DS", "Lublin": "LU", "Lubusz": "LB",
        "Mazovia": "MZ", "Opole Voivodeship": "OP", "Podlasie": "PD",
        "Pomerania": "PM", "Silesia": "SL", "Subcarpathia": "PK",
        "Świętokrzyskie": "SK", "Warmia-Masuria": "WN",
        "West Pomerania": "ZP",
    },
    "NL": {
        "Drenthe": "DR", "Flevoland": "FL", "Friesland": "FR",
        "Groningen": "GR", "Guelders": "GE", "Limburg": "LI",
        "North Brabant": "NB", "North Holland": "NH", "Overijssel": "OV",
        "South Holland": "ZH", "Utrecht": "UT", "Zeeland": "ZE",
    },
    "MY": {
        "Johor": "JHR", "Kedah": "KDH", "Kelantan": "KTN",
        "Kuala Lumpur": "KUL", "Labuan": "LBN", "Melaka": "MLK",
        "Negeri Sembilan": "NSN", "Pahang": "PHG", "Perak": "PRK",
        "Perlis": "PLS", "Pulau Pinang": "PNG", "Putrajaya": "PJY",
        "Sabah": "SBH", "Sarawak": "SWK", "Selangor": "SGR",
        "Terengganu": "TRG",
    },
    "HU": {
        "Bács-Kiskun": "BK", "Baranya": "BA", "Békés": "BE",
        "Borsod-Abaúj-Zemplén": "BZ", "Budapest": "BU", "Csongrád": "CS",
        "Fejér": "FE", "Győr-Moson-Sopron": "GS", "Hajdú-Bihar": "HB",
        "Heves": "HE", "Jász-Nagykun-Szolnok": "JN",
        "Komárom-Esztergom": "KE", "Pest": "PE", "Somogy": "SO",
        "Szabolcs-Szatmár-Bereg": "SZ", "Tolna": "TO", "Vas": "VA",
        "Veszprém": "VE", "Zala": "ZA",
    },
    "AT": {
        "Kaernten": "K", "Niederösterreich": "NÖ", "Oberösterreich": "OÖ",
        "Salzburg": "S", "Steiermark": "ST", "Wien": "W",
    },
    "BE": {"Bruxelles-Capitale": "BRU", "Vlaanderen": "VLG", "Wallonie": "WAL"},
    "IN": {"Andhra Pradesh": "AP", "Uttar Pradesh": "UP"},
    # The thirteen post-2016 regions only. The pre-2016 names the pool also
    # carries (Aquitaine, Limousin, Picardie, ...) were never given codes.
    "FR": {
        "Auvergne-Rhône-Alpes": "ARA", "Bourgogne-Franche-Comté": "BFC",
        "Bretagne": "BRE", "Centre-Val de Loire": "CVL", "Corse": "COR",
        "Grand Est": "GES", "Hauts-de-France": "HDF", "Normandie": "NOR",
        "Nouvelle-Aquitaine": "NAQ", "Occitanie": "OCC",
        "Pays de la Loire": "PDL",
        "Provence-Alpes-Côte d'Azur": "PAC", "Île-de-France": "IDF",
    },
}

# Type words the pool writes in front of, or behind, a subdivision's own name.
# Dropping one is a short form in its own right and needs no table, which is
# what the regions with no alphabetic code shorten through.
SUBDIVISION_TYPE_PREFIXES = ("provincie", "province", "kanton", "canton de",
                             "canton", "region", "regione", "co.", "county of")
SUBDIVISION_TYPE_SUFFIXES = ("voivodeship", "province", "county", "region")

_NOISE = re.compile(r"[^0-9a-z]+")


def normalize_subdivision(name: str) -> str:
    """Fold one subdivision name to the key the table is looked up by.

    Accents go, case goes, and every run of punctuation or space becomes one
    space: ``Île-de-France``, ``ile de france`` and ``ILE-DE-FRANCE`` are one
    key, and so are ``São Paulo`` and the pool's own unaccented ``Sao Paulo``.
    """
    folded = unicodedata.normalize("NFKD", str(name).casefold())
    stripped = "".join(ch for ch in folded if not unicodedata.combining(ch))
    return _NOISE.sub(" ", stripped).strip()


_CODES: dict[str, dict[str, str]] = {
    region: {normalize_subdivision(name): code for name, code in entries.items()}
    for region, entries in SUBDIVISION_CODES.items()
}


_TYPE_PREFIXES = tuple(normalize_subdivision(prefix).split()
                       for prefix in SUBDIVISION_TYPE_PREFIXES)
_TYPE_SUFFIXES = tuple(normalize_subdivision(suffix).split()
                       for suffix in SUBDIVISION_TYPE_SUFFIXES)


def subdivision_code(region: str, name: str) -> str | None:
    """The official code for one region's subdivision, or ``None``."""
    return _CODES.get(str(region or "").upper(), {}).get(normalize_subdivision(name))


def strip_subdivision_type(name: str) -> str | None:
    """``Provincie Limburg`` -> ``Limburg``, or ``None`` if there is no type word.

    The comparison is folded but the returned text is cut out of the original,
    so ``Kanton Zürich`` keeps its umlaut.
    """
    words = str(name).split()
    if len(words) < 2:
        return None
    # Folded word by word, so `Co.` matches the `co.` in the table and `Kanton`
    # would match a `KANTON` a re-export wrote in capitals.
    folded = [normalize_subdivision(word) for word in words]
    for parts in _TYPE_PREFIXES:
        if len(words) > len(parts) and folded[: len(parts)] == parts:
            return " ".join(words[len(parts):])
    for parts in _TYPE_SUFFIXES:
        if len(words) > len(parts) and folded[-len(parts):] == parts:
            return " ".join(words[: -len(parts)])
    return None


def short_subdivision(region: str, name: str) -> str | None:
    """The shortest honest form of one state: its code, else its bare name.

    ``None`` means there is no short form and the caller writes it in full.
    """
    return subdivision_code(region, name) or strip_subdivision_type(name)


__all__ = [
    "SUBDIVISION_CODES",
    "SUBDIVISION_TYPE_PREFIXES",
    "SUBDIVISION_TYPE_SUFFIXES",
    "normalize_subdivision",
    "short_subdivision",
    "strip_subdivision_type",
    "subdivision_code",
]
