"""The value a slot is filled with."""

from src.edit_regen.data.templates.planning import Slot
from src.edit_regen.data.templates.values import slot_value
from tests.data.templates.builders import BR_PROFILE


def test_a_date_slot_renders_the_drawn_layout():
    slot = Slot(0, 5, "date_of_birth", "1/2/1980")
    assert slot_value(BR_PROFILE, slot, date="17 May 1992") == "17 May 1992"


def test_a_date_slot_falls_back_to_the_profiles_own_date_verbatim():
    """`date=None` is what the build passes when either side would not parse."""
    slot = Slot(0, 5, "date_of_birth", "1/2/1980")
    assert slot_value(BR_PROFILE, slot) == "1980-05-17"
