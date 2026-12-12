"""Identifying units of a gold value (trimmed: the two token sets `persons` uses).

Trimmed copy for regen_train's `src/edit_regen/datagen`: only `NAME_STOP_TOKENS` and `ROLE_LOCAL_PARTS` are kept,
verbatim, from pii_masker's `src/benchmarks/units.py` (commit 0cecc09), for the trimmed `persons`. The identifying
units themselves are scrubber-benchmark code and are not ported.
"""

from __future__ import annotations

NAME_STOP_TOKENS = frozenset(
    {
        "mrs", "miss", "prof", "sir", "dame", "lady", "lord", "herr", "frau", "señor", "senor", "señora", "senora",
        "monsieur", "madame", "mademoiselle", "pan", "pani", "sri", "shri", "smt", "van", "von", "der", "den", "des",
        "del", "della", "dela", "bin", "ibn", "bint", "abu", "the", "and", "und", "jnr", "snr", "esq", "phd", "md",
    }
)
# Local parts of role accounts rather than people.
ROLE_LOCAL_PARTS = frozenset(
    {
        "info", "contact", "support", "help", "admin", "administrator", "office", "hello", "sales", "press", "team",
        "noreply", "no-reply", "donotreply", "mail", "email", "webmaster", "postmaster", "hostmaster", "root",
        "user", "customer", "service", "services", "billing", "jobs", "careers", "hr", "marketing", "newsletter",
        "news", "media", "privacy", "legal", "security", "abuse", "feedback", "enquiries", "inquiries", "reception",
        "voter", "elections", "election", "test", "example", "demo", "sample", "claims", "orders", "accounts",
        "payments", "invoices", "finance", "recruiting", "recruitment", "partners", "partnerships", "investor",
        "investors", "booking", "bookings", "reservations", "compliance", "notifications", "notification", "alerts",
    }
)
