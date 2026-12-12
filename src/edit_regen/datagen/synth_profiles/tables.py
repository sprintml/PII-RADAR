"""Curated per-country tables: the facts no dataset on disk supplies.

A value belongs here only when there is no authority to derive it from.
"""

from __future__ import annotations

from types import MappingProxyType

# Record language, used for the street lexicon and the occupation lookup.
LANGUAGE_BY_REGION = MappingProxyType(
    {
        "AD": "es", "AE": "ar", "AL": "sq", "AR": "es", "AS": "en", "AT": "de", "AU": "en", "AX": "sv",
        "AZ": "az", "BD": "bn", "BE": "nl", "BG": "bg", "BM": "en", "BR": "pt", "BY": "ru", "CA": "en",
        "CC": "en", "CH": "de", "CL": "es", "CN": "zh", "CO": "es", "CR": "es", "CX": "en", "CY": "el",
        "CZ": "cs", "DE": "de", "DK": "da", "DO": "es", "DZ": "ar", "EC": "es", "EE": "et", "ES": "es",
        "FI": "fi", "FK": "en", "FM": "en", "FO": "da", "FR": "fr", "GB": "en", "GF": "fr", "GG": "en",
        "GI": "en", "GL": "da", "GP": "fr", "GS": "en", "GT": "es", "GU": "en", "HK": "zh", "HM": "en",
        "HN": "es", "HR": "hr", "HT": "fr", "HU": "hu", "ID": "id", "IE": "en", "IM": "en", "IN": "en",
        "IO": "en", "IS": "is", "IT": "it", "JE": "en", "JP": "ja", "KE": "en", "KR": "ko", "LI": "de",
        "LK": "en", "LT": "lt", "LU": "fr", "LV": "lv", "MA": "fr", "MC": "fr", "MD": "ro", "MH": "en",
        "MK": "mk", "MO": "zh", "MP": "en", "MQ": "fr", "MT": "en", "MW": "en", "MX": "es", "MY": "ms",
        "NC": "fr", "NF": "en", "NL": "nl", "NO": "no", "NR": "en", "NU": "en", "NZ": "en", "PA": "es",
        "PE": "es", "PF": "fr", "PH": "en", "PK": "en", "PL": "pl", "PM": "fr", "PN": "en", "PR": "es",
        "PT": "pt", "PW": "en", "RE": "fr", "RO": "ro", "RS": "sr", "RU": "ru", "SE": "sv", "SG": "en",
        "SI": "sl", "SJ": "no", "SK": "sk", "SM": "it", "TC": "en", "TH": "th", "TR": "tr", "UA": "uk",
        "US": "en", "UY": "es", "VA": "it", "VI": "en", "WF": "fr", "WS": "en", "YT": "fr", "ZA": "en",
    }
)

# Where each country's name pool comes from (`name_pools.SOURCE_*`); everything else falls back to the
# rank-capped names-dataset pool, natively or through the donor map below.
NAME_SOURCE_BY_REGION = MappingProxyType(
    {
        "PL": "registry:pl_pesel",
        "FR": "registry:fr_insee",
        "SE": "registry:se_scb",
        "BR": "faker:pt_BR",  # IBGE supplies only the weights (`name_pools.weighted_by_registry`): it strips accents
        "DE": "faker:de_DE",
        "IT": "faker:it_IT",
        "ES": "faker:es_ES",
        "NL": "faker:nl_NL",
        "DK": "faker:da_DK",
    }
)

# The script a name must be written in to belong to a language; a language absent here skips the check.
SCRIPT_BY_LANGUAGE = MappingProxyType(
    {
        **{lang: "Latn" for lang in (
            "az", "cs", "da", "de", "en", "es", "et", "fi", "fr", "hr", "hu", "id", "is", "it", "lt", "lv",
            "ms", "nl", "no", "pl", "pt", "ro", "sk", "sl", "sq", "sv", "tr",
        )},
        **{lang: "Cyrl" for lang in ("bg", "mk", "ru", "uk")},
        "el": "Grek",
        "ko": "Hang",
        "zh": "Hans",
    }
)

# Donor country for name pools where `names-dataset` has none; the donor is recorded in `provenance`.
NAME_POOL_REGION_BY_REGION = MappingProxyType(
    {
        "AS": "US", "AU": "GB", "AX": "FI", "BM": "GB", "BY": "RU", "CC": "AU", "CX": "AU", "DO": "PR",
        "FK": "GB", "FM": "US", "FO": "DK", "GF": "FR", "GG": "GB", "GI": "GB", "GL": "DK", "GP": "FR",
        "GS": "GB", "GU": "US", "HM": "AU", "IM": "GB", "IO": "GB", "JE": "GB", "KE": "ZA", "LI": "CH",
        "LK": "IN", "LV": "LT", "MC": "FR", "MH": "US", "MK": "RS", "MP": "US", "MQ": "FR", "MW": "ZA",
        "NC": "FR", "NF": "AU", "NR": "AU", "NU": "NZ", "NZ": "GB", "PF": "FR", "PK": "IN", "PM": "FR",
        "PN": "GB", "PW": "US", "RE": "FR", "RO": "MD", "SJ": "NO", "SK": "CZ", "SM": "IT", "TC": "GB",
        "TH": "MY", "UA": "RU", "VA": "IT", "VI": "US", "WF": "FR", "WS": "NZ", "YT": "FR",
    }
)

# Countries that write the family name first; affects only the composed `name`.
FAMILY_NAME_FIRST_REGIONS = frozenset({"CN", "HK", "HU", "JP", "KR", "MO", "TW", "VN"})

# Each entry must fold to one token of `textlike.STREET_TYPES_BY_LANGUAGE`; compounds like `Bahnhofstrasse` miss.
STREET_TYPE_BY_LANGUAGE = MappingProxyType(
    {
        "en": ("Street", "Avenue", "Road", "Lane", "Drive", "Boulevard", "Court", "Place", "Way", "Terrace"),
        "fr": ("Rue", "Avenue", "Boulevard", "Impasse", "Allée", "Chemin", "Place", "Quai", "Route"),
        "de": ("Strasse", "Weg", "Allee", "Platz", "Gasse", "Ring", "Damm", "Ufer", "Chaussee"),
        "es": ("Calle", "Avenida", "Plaza", "Paseo", "Camino", "Carretera", "Ronda", "Via"),
        "it": ("Via", "Viale", "Piazza", "Corso", "Vicolo", "Strada", "Largo", "Piazzale"),
        "pl": ("Ulica", "Aleja", "Plac", "Osiedle", "Bulwar", "Rondo"),
        "nl": ("Straat", "Laan", "Weg", "Plein", "Singel", "Gracht", "Kade", "Dijk", "Dreef"),
        "pt": ("Rua", "Avenida", "Travessa", "Largo", "Praça", "Estrada", "Alameda"),
        "sv": ("Gatan", "Vägen", "Gränden", "Torget", "Allén"),
        "da": ("Gade", "Vej", "Allé", "Plads", "Boulevard"),
        "cs": ("Ulice", "Náměstí", "Třída", "Nábřeží"),
        "fi": ("Katu", "Tie", "Kuja", "Polku", "Puistotie", "Raitti"),
    }
)

# Languages with no entry above are not judged, so the street is composed in English.
DEFAULT_STREET_TYPES = STREET_TYPE_BY_LANGUAGE["en"]

# Where the thoroughfare type sits relative to the toponym.
TYPE_FIRST_LANGUAGES = frozenset({"es", "it", "pl", "cs", "fr", "pt"})

# Address component order per language family.
ADDRESS_ORDER_ANGLO = ("building_number", "street", "city", "state", "postcode", "country")
ADDRESS_ORDER_EURO = ("street", "building_number", "postcode", "city", "country")
ADDRESS_ORDER_CJK = ("postcode", "state", "city", "street", "building_number", "country")

ADDRESS_ORDER_BY_REGION = MappingProxyType(
    {
        **{r: ADDRESS_ORDER_ANGLO for r in ("US", "GB", "CA", "AU", "NZ", "IE", "IN", "ZA", "PH", "SG", "MY")},
        **{r: ADDRESS_ORDER_CJK for r in ("JP", "CN", "KR", "HK", "MO", "TW")},
    }
)

# Reserved and documentation domains are excluded by construction; `example.com` would score SUSPECT.
GLOBAL_EMAIL_DOMAINS = ("gmail.com", "outlook.com", "hotmail.com", "yahoo.com", "proton.me", "icloud.com")

EMAIL_DOMAINS_BY_REGION = MappingProxyType(
    {
        "PL": ("wp.pl", "onet.pl", "interia.pl", "o2.pl"),
        "DE": ("web.de", "gmx.de", "t-online.de"),
        "FR": ("orange.fr", "free.fr", "laposte.net", "sfr.fr"),
        "GB": ("btinternet.com", "sky.com", "virginmedia.com"),
        "IT": ("libero.it", "virgilio.it", "alice.it"),
        "ES": ("terra.es", "telefonica.net"),
        "NL": ("ziggo.nl", "kpnmail.nl"),
        "SE": ("telia.com", "bredband.net"),
        "NO": ("online.no", "broadpark.no"),
        "DK": ("mail.dk", "stofanet.dk"),
        "FI": ("elisanet.fi", "kolumbus.fi"),
        "CZ": ("seznam.cz", "centrum.cz"),
        "SK": ("azet.sk", "zoznam.sk"),
        "HU": ("freemail.hu", "citromail.hu"),
        "RO": ("yahoo.ro", "clicknet.ro"),
        "BG": ("abv.bg", "mail.bg"),
        "RU": ("mail.ru", "yandex.ru", "rambler.ru"),
        "UA": ("ukr.net", "meta.ua"),
        "BR": ("uol.com.br", "bol.com.br", "terra.com.br"),
        "MX": ("prodigy.net.mx",),
        "AR": ("fibertel.com.ar",),
        "JP": ("docomo.ne.jp", "ezweb.ne.jp", "nifty.com"),
        "KR": ("naver.com", "daum.net", "hanmail.net"),
        "CN": ("qq.com", "163.com", "126.com", "sina.com"),
        "IN": ("rediffmail.com", "sify.com"),
        "TR": ("mynet.com", "superonline.com"),
        "PT": ("sapo.pt", "netcabo.pt"),
        "GR": ("otenet.gr", "in.gr"),
        "IL": ("walla.co.il", "bezeqint.net"),
        "ZA": ("mweb.co.za", "telkomsa.net"),
        "AU": ("bigpond.com", "optusnet.com.au"),
        "CA": ("sympatico.ca", "rogers.com"),
        "US": ("aol.com", "comcast.net", "verizon.net"),
    }
)

# Never scored; they exist to generate the corporate e-mail and URL domains.
EMPLOYER_SUFFIX_BY_LANGUAGE = MappingProxyType(
    {
        "en": ("Ltd", "Group", "Holdings", "Partners", "Solutions", "Industries", "Systems"),
        "de": ("GmbH", "AG", "KG", "Werke", "Gruppe"),
        "fr": ("SARL", "SA", "Groupe", "Industries"),
        "es": ("SA", "SL", "Grupo", "Industrias"),
        "it": ("SpA", "Srl", "Gruppo"),
        "pl": ("Sp. z o.o.", "SA", "Grupa"),
        "nl": ("BV", "NV", "Groep"),
        "pt": ("Lda", "SA", "Grupo"),
        "sv": ("AB", "Gruppen"),
        "da": ("A/S", "ApS"),
        "no": ("AS", "ASA"),
        "fi": ("Oy", "Oyj"),
        "cs": ("s.r.o.", "a.s."),
        "ru": ("OOO", "ZAO"),
        "ja": ("KK", "Corporation"),
        "zh": ("Group", "Holdings"),
    }
)

DEFAULT_EMPLOYER_SUFFIXES = EMPLOYER_SUFFIX_BY_LANGUAGE["en"]

# Real issuer ranges; lengths agree with `checks.cards.CARD_BRANDS`. Weighted because a flat brand mix is a fingerprint.
CARD_IIN_WEIGHTS = (
    # (brand, iin prefix, total length, weight)
    ("visa", "400934", 16, 0.14),
    ("visa", "424631", 16, 0.13),
    ("visa", "453201", 16, 0.12),
    ("visa", "489537", 16, 0.06),
    # The legacy 13-digit Visa needs a short IIN, or its body space is smaller than its share of a 10M build.
    ("visa", "4539", 13, 0.02),
    ("mastercard", "510510", 16, 0.10),
    ("mastercard", "522821", 16, 0.09),
    ("mastercard", "545454", 16, 0.08),
    ("mastercard2", "222100", 16, 0.04),
    ("mastercard2", "271612", 16, 0.03),
    ("amex", "371449", 15, 0.05),
    ("amex", "340353", 15, 0.04),
    ("discover", "601100", 16, 0.03),
    ("discover", "644510", 16, 0.02),
    ("jcb", "353011", 16, 0.02),
    ("diners", "360015", 14, 0.01),
    ("unionpay", "622202", 16, 0.02),
)

# Real IEEE OUIs; the locally-administered bit is clear in every one.
OUI_PREFIXES = (
    "00:1A:2B", "00:1B:63", "00:03:93", "00:05:02", "00:0A:27", "00:0D:93", "00:16:CB", "00:17:F2",
    "00:1E:C2", "00:21:E9", "00:23:DF", "00:25:00", "00:26:BB", "00:50:56", "00:0C:29", "00:1C:14",
    "00:1D:D8", "00:15:5D", "00:03:FF", "00:12:5A", "00:17:FA", "00:1D:D9", "00:22:48", "00:25:AE",
    "00:04:AC", "00:06:29", "00:09:6B", "00:11:25", "00:14:5E", "00:17:EF", "00:1A:64", "00:21:5E",
    "00:07:E9", "00:13:20", "00:15:17", "00:19:D1", "00:1B:21", "00:1E:67", "00:21:6A", "00:24:D7",
    "00:0E:35", "00:12:F0", "00:16:76", "00:1B:77", "00:1F:3B", "00:22:FA", "00:26:C6", "00:27:10",
    "00:01:E6", "00:04:EA", "00:0B:CD", "00:0E:7F", "00:11:0A", "00:14:38", "00:17:08", "00:1A:4B",
    "00:1C:C4", "00:1F:29", "00:21:5A", "00:23:7D", "00:25:B3", "00:26:55", "00:30:6E", "00:60:B0",
    "00:0F:1F", "00:13:72", "00:15:C5", "00:18:8B", "00:1A:A0", "00:1C:23", "00:1E:4F", "00:21:70",
    "00:23:AE", "00:24:E8", "00:26:B9", "00:B0:D0", "00:C0:4F", "00:1D:09", "00:19:B9", "00:16:36",
    "00:0A:95", "00:0D:93", "00:14:51", "00:16:CB", "00:17:F2", "00:19:E3", "00:1B:63", "00:1E:52",
    "00:21:E9", "00:23:32", "00:25:BC", "00:26:4A", "00:3E:E1", "00:88:65", "00:C6:10", "00:F4:B9",
    "00:02:B3", "00:04:23", "00:07:E9", "00:0E:0C", "00:11:11", "00:13:20", "00:15:00", "00:16:76",
    "00:19:D1", "00:1B:21", "00:1C:C0", "00:1E:64", "00:21:6A", "00:22:FB", "00:24:D6", "00:27:0E",
    "00:1F:16", "00:22:15", "00:24:8C", "00:E0:4C", "00:1F:D0", "00:24:1D", "00:26:18", "00:E0:91",
)

# Approximate population in millions for the log-weighted mix; only the order of magnitude matters.
POPULATION_MILLIONS_BY_REGION = MappingProxyType(
    {
        "AD": 0.08, "AE": 9.4, "AL": 2.8, "AR": 45.8, "AS": 0.05, "AT": 9.0, "AU": 26.0, "AX": 0.03,
        "AZ": 10.1, "BD": 171.0, "BE": 11.7, "BG": 6.5, "BM": 0.06, "BR": 215.0, "BY": 9.2, "CA": 38.9,
        "CC": 0.001, "CH": 8.8, "CL": 19.6, "CN": 1412.0, "CO": 51.9, "CR": 5.2, "CX": 0.002, "CY": 1.3,
        "CZ": 10.5, "DE": 84.0, "DK": 5.9, "DO": 11.2, "DZ": 44.9, "EC": 18.0, "EE": 1.3, "ES": 47.6,
        "FI": 5.6, "FK": 0.004, "FM": 0.11, "FO": 0.05, "FR": 68.0, "GB": 67.0, "GF": 0.3, "GG": 0.06,
        "GI": 0.03, "GL": 0.06, "GP": 0.4, "GS": 0.001, "GT": 17.6, "GU": 0.17, "HK": 7.3, "HM": 0.001,
        "HN": 10.4, "HR": 3.9, "HT": 11.6, "HU": 9.6, "ID": 275.0, "IE": 5.1, "IM": 0.08, "IN": 1417.0,
        "IO": 0.003, "IS": 0.38, "IT": 59.0, "JE": 0.10, "JP": 125.0, "KE": 54.0, "KR": 51.7, "LI": 0.04,
        "LK": 22.2, "LT": 2.8, "LU": 0.64, "LV": 1.9, "MA": 37.5, "MC": 0.04, "MD": 2.6, "MH": 0.04,
        "MK": 2.1, "MO": 0.68, "MP": 0.05, "MQ": 0.36, "MT": 0.53, "MW": 20.4, "MX": 127.0, "MY": 33.9,
        "NC": 0.29, "NF": 0.002, "NL": 17.6, "NO": 5.5, "NR": 0.013, "NU": 0.002, "NZ": 5.1, "PA": 4.4,
        "PE": 34.0, "PF": 0.31, "PH": 115.0, "PK": 236.0, "PL": 37.7, "PM": 0.006, "PN": 0.0005,
        "PR": 3.2, "PT": 10.3, "PW": 0.018, "RE": 0.86, "RO": 19.0, "RS": 6.7, "RU": 144.0, "SE": 10.5,
        "SG": 5.9, "SI": 2.1, "SJ": 0.003, "SK": 5.4, "SM": 0.034, "TC": 0.046, "TH": 71.7, "TR": 85.0,
        "UA": 38.0, "US": 333.0, "UY": 3.4, "VA": 0.001, "VI": 0.087, "WF": 0.011, "WS": 0.22,
        "YT": 0.32, "ZA": 60.0,
    }
)

DEFAULT_POPULATION_MILLIONS = 1.0

# Countries that commonly suffix a letter to the building number.
BUILDING_SUFFIX_REGIONS = frozenset({"NL", "BE", "DE", "AT", "CH", "PL", "CZ", "SK", "DK", "SE", "NO"})

# Registries that store only a prefix of the postcode (UK outward code, Canadian FSA, NL four digits,
# IE routing key). `(separator, template)`, expanded by `geo.complete_postcode` and appended after
# the first token, never inside it: `9` a digit, `A` a letter from the region's set, `X` either.
POSTCODE_COMPLETION_BY_REGION = MappingProxyType(
    {
        "GB": (" ", "9AA"),
        "CA": (" ", "9A9"),
        "NL": (" ", "AA"),
        "IE": (" ", "XXXX"),
    }
)

# The UK deliberately excludes C, I, K, M, O and V from the final two letters of a postcode.
POSTCODE_LETTERS_BY_REGION = MappingProxyType(
    {
        "GB": "ABDEFGHJLNPQRSTUWXYZ",
        "CA": "ABCEGHJKLMNPRSTVWXYZ",
    }
)
DEFAULT_POSTCODE_LETTERS = "ABCDEFGHJKLMNPRSTVWXYZ"
