"""Birth-date layouts: the localized inventory, month names and English ordinals."""

import pytest

from src.edit_regen.data.templates.dates import (
    NUMERIC_FORMATS,
    date_formats,
    english_ordinal,
    render_date,
)


@pytest.mark.parametrize("language", ["en", "de", "fr", "es", "pl", "hu", "vi", "ja", "ko", "zz"])
def test_every_language_offers_the_six_numeric_layouts_and_ten_of_its_own(language):
    layouts = date_formats(language)
    assert len(layouts) == 16
    assert layouts[:6] == NUMERIC_FORMATS
    rendered = {render_date(17, 5, 1992, layout, language=language) for layout in layouts}
    assert len(rendered) > 8


@pytest.mark.parametrize("language,expected", [
    ("en", "17 May 1992"), ("de", "17. Mai 1992"), ("es", "17 de mayo de 1992"),
    ("pl", "17 maja 1992"), ("ja", "1992年5月17日"), ("ko", "1992년 5월 17일"),
    ("hu", "1992. május 17."), ("vi", "ngày 17 tháng 5 năm 1992"),
])
def test_a_localized_layout_names_the_month_in_the_documents_language(language, expected):
    assert render_date(17, 5, 1992, date_formats(language)[6], language=language) == expected


def test_english_ordinals_follow_the_last_digit_and_the_teens():
    assert [f"{n}{english_ordinal(n)}" for n in (1, 2, 3, 4, 11, 12, 13, 21, 22, 23, 31)] == [
        "1st", "2nd", "3rd", "4th", "11th", "12th", "13th", "21st", "22nd", "23rd", "31st"]
