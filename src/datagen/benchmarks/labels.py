"""The word lists that classify a free-form Privasis attribute key ending in `_name` (`templates.types` reads them)."""

# A `*_name` key whose stem names an institution or a thing, not a person.
ORGANIZATION_NAME_STEMS = (
    "company", "organization", "organisation", "employer", "hospital", "clinic", "school", "university", "college",
    "bank", "court", "agency", "firm", "business", "institution", "department", "insurer", "insurance", "vendor",
    "supplier", "provider", "platform", "team", "club", "church", "ngo", "charity", "foundation", "ministry",
    "authority", "station", "practice", "pharmacy", "hotel", "airline", "shop", "store", "restaurant", "law_firm",
    "publisher", "network", "brand",
)
THING_NAME_STEMS = (
    "event", "project", "product", "program", "programme", "course", "drug", "medication", "medicine", "file",
    "document", "report", "case", "policy", "plan", "scheme", "award", "prize", "campaign", "festival", "conference",
    "workshop", "ceremony", "exhibition", "tournament", "match", "game", "app", "software", "system", "tool", "device",
    "vehicle", "ship", "boat", "vessel", "street", "road", "river", "mountain", "place", "venue", "building", "route",
    "trail", "domain", "server", "database", "dataset", "table", "model", "species", "breed", "dish", "recipe", "yarn",
    "color", "colour", "pet", "horse", "dog", "cat", "job", "role", "position", "title", "user", "account", "group",
    "category", "type", "kind", "class",
)
# Keys that hold a relative's or contact's name without saying `_name`.
PERSON_KEYS = frozenset(
    {
        "father", "mother", "spouse", "husband", "wife", "son", "daughter", "brother", "sister", "sibling", "partner",
        "guardian", "parent", "child", "next_of_kin", "emergency_contact", "deceased", "beneficiary", "applicant",
        "petitioner", "claimant", "patient", "employee", "tenant", "landlord", "witness", "declarant",
    }
)
