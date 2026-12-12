# Metric subset extracted from pii_masker; see PROVENANCE.json.
from __future__ import annotations

STREET_STOP_TOKENS = frozenset(
    {
        "street", "st", "str", "strasse", "straße", "avenue", "ave", "av", "road", "rd", "lane", "ln", "drive", "dr",
        "boulevard", "blvd", "bd", "way", "court", "ct", "place", "pl", "square", "sq", "terrace", "ter", "circle",
        "cir", "highway", "hwy", "freeway", "fwy", "parkway", "pkwy", "route", "rte", "trail", "trl", "path", "row",
        "crescent", "cres", "close", "alley", "walk", "loop", "turnpike", "pike", "landing", "plaza", "promenade",
        "esplanade", "quay", "wharf", "rue", "chemin", "allée", "allee", "impasse", "cours", "quai", "calle", "avenida",
        "carrer", "paseo", "camino", "plaza", "rua", "travessa", "largo", "praça", "praca", "alameda", "via", "viale",
        "corso", "piazza", "vicolo", "platz", "weg", "gasse", "ring", "damm", "chaussee", "ulica", "ul", "aleja", "al",
        "plac", "osiedle", "os", "straat", "laan", "plein", "weg", "gracht", "kade", "gata", "gatan", "vägen", "vagen",
        "vej", "gade", "allé", "utca", "tér", "út", "nábřeží", "náměstí", "ulice", "třída", "улица", "ул", "проспект",
        "пр", "переулок", "пер", "бульвар", "шоссе", "дом", "caddesi", "cadde", "cad", "sokak", "sokağı", "sok",
        "bulvarı", "bulvar", "mahallesi", "mahalle", "mah", "no", "nr", "number", "postcode", "zip", "box", "pobox",
        "רחוב", "רח", "שדרות", "שד", "דרך", "סמטת", "כיכר", "שارع", "شارع", "طريق", "جادة", "زنقة", "حي", "ถนน", "ซอย",
        "ตรอก", "หมู่", "แขวง", "เขต", "ตำบล", "อำเภอ", "จังหวัด", "मार्ग", "रोड", "गली", "सड़क", "नगर", "सेक्टर",
    }
)
