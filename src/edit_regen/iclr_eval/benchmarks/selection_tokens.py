# Metric subset extracted from pii_masker; see PROVENANCE.json.
from __future__ import annotations

from functools import lru_cache
EXPECTED_ICU = '73.1'
EXPECTED_PYICU = '2.16.2'
TOKENIZER_POLICY = 'icu-word-nonwhitespace-language-locale-v1'

@lru_cache(maxsize=1)
def tokenizer_info() -> dict[str, str]:
    try:
        import icu
    except ImportError as error:
        raise RuntimeError('Selection metrics require PyICU==2.16.2 built against ICU 73.1.') from error
    if (icu.ICU_VERSION, icu.VERSION) != (EXPECTED_ICU, EXPECTED_PYICU):
        raise RuntimeError(f'Selection tokenizer requires ICU {EXPECTED_ICU}/PyICU {EXPECTED_PYICU}; found {icu.ICU_VERSION}/{icu.VERSION}. Use the pinned runtime.')
    return {'policy': TOKENIZER_POLICY, 'icu': icu.ICU_VERSION, 'pyicu': icu.VERSION, 'unicode': icu.UNICODE_VERSION}

def locale_name(language: object) -> str:
    name = str(language or '').strip().lower().replace('-', '_')
    aliases = {'english': 'en', 'german': 'de', 'french': 'fr', 'spanish': 'es', 'italian': 'it', 'dutch': 'nl', 'portuguese': 'pt', 'chinese': 'zh', 'japanese': 'ja', 'korean': 'ko', 'arabic': 'ar'}
    name = aliases.get(name, name)
    if not name or name in {'unknown', 'und', 'none', 'mixed', 'mul'}:
        return ''
    return name

def _code_point_offsets(text: str) -> dict[int, int] | None:
    """UTF-16 index -> code point index, or None when the two already coincide.

    The encode is one C-level pass over the text, so the per-character loop only runs for
    the rare document that actually carries an astral character.
    """
    if len(text.encode('utf-16-le', 'surrogatepass')) == 2 * len(text):
        return None
    offsets = {0: 0}
    utf16 = 0
    for index, char in enumerate(text, 1):
        utf16 += 2 if ord(char) > 65535 else 1
        offsets[utf16] = index
    return offsets

@lru_cache(maxsize=None)
def _word_iterator(locale: str) -> object:
    import icu
    return icu.BreakIterator.createWordInstance(icu.Locale(locale))

def source_tokens(text: str, language: object=None) -> list[tuple[int, int]]:
    tokenizer_info()
    offsets = _code_point_offsets(text)
    iterator = _word_iterator(locale_name(language))
    iterator.setText(text)
    start = iterator.first()
    spans = []
    for end in iterator:
        left, right = (start, end) if offsets is None else (offsets[start], offsets[end])
        token = text[left:right]
        if token and (not token.isspace()):
            spans.append((left, right))
        start = end
    return spans
