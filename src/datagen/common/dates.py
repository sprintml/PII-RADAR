"""Date format tuples. Order is load-bearing: the first format that parses wins."""

from __future__ import annotations

# The repo's own renderings, as written by the Privasis refill and the story fills.
PRIVASIS_DATE_FORMATS = ("%Y-%m-%d", "%d/%m/%Y", "%m/%d/%Y", "%d.%m.%Y", "%B %d, %Y", "%d %B %Y", "%b %d, %Y")
# Those plus the hyphenated and ISO-ish variants the external datasets use.
PARSE_DATE_FORMATS = (
    *PRIVASIS_DATE_FORMATS,
    "%d-%m-%Y",
    "%m-%d-%Y",
    "%Y/%m/%d",
    "%Y.%m.%d",
    "%d %b %Y",
    "%B %d %Y",
    "%d/%m/%y",
    "%m/%d/%y",
)
