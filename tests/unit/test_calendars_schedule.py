from datetime import date

import pytest

from yubi_bond.calendars import BusinessDay, Calendar, easter_sunday, get_calendar, register_calendar
from yubi_bond.dates import add_months, parse_date
from yubi_bond.errors import InvalidDate, InvalidTermSheet, UnknownCalendar
from yubi_bond.schedule import QuasiGrid, Stub, generate_schedule

D = date


@pytest.mark.parametrize("year,expected", [(2000, D(2000, 4, 23)), (2019, D(2019, 4, 21)),
                                           (2024, D(2024, 3, 31)), (2025, D(2025, 4, 20)),
                                           (2038, D(2038, 4, 25))])
def test_easter(year, expected):
    assert easter_sunday(year) == expected


def test_us_holidays_2024():
    us = get_calendar("US")
    assert sorted(us.holidays(2024)) == [
        D(2024, 1, 1), D(2024, 1, 15), D(2024, 2, 19), D(2024, 3, 29), D(2024, 5, 27), D(2024, 6, 19),
        D(2024, 7, 4), D(2024, 9, 2), D(2024, 10, 14), D(2024, 11, 11), D(2024, 11, 28), D(2024, 12, 25),
    ]


def test_us_observed_rules():
    us = get_calendar("US")
    assert D(2021, 7, 5) in us.holidays(2021)  # 4-Jul-2021 Sunday -> Monday
    assert D(2020, 7, 3) in us.holidays(2020)  # 4-Jul-2020 Saturday -> Friday
    assert D(2021, 12, 31) not in us.holidays(2021)  # Saturday New Year not moved back
    assert D(2021, 6, 18) not in us.holidays(2021)  # Juneteenth only from 2022


def test_india_fixed_holidays():
    ind = get_calendar("IN")
    for d in (D(2025, 1, 26), D(2025, 5, 1), D(2025, 8, 15), D(2025, 10, 2), D(2025, 12, 25)):
        assert d in ind.holidays(2025)


def test_business_day_conventions():
    cal = Calendar()
    sat = D(2024, 8, 31)  # Saturday, month end
    assert cal.adjust(sat, BusinessDay.FOLLOWING) == D(2024, 9, 2)
    assert cal.adjust(sat, BusinessDay.MODIFIED_FOLLOWING) == D(2024, 8, 30)
    assert cal.adjust(sat, BusinessDay.PRECEDING) == D(2024, 8, 30)
    assert cal.adjust(D(2024, 6, 1), BusinessDay.MODIFIED_PRECEDING) == D(2024, 6, 3)
    assert cal.adjust(sat, BusinessDay.UNADJUSTED) == sat


def test_settlement_t_plus_n():
    us = get_calendar("US")
    assert us.advance(D(2024, 7, 3), 1) == D(2024, 7, 5)  # skips 4-Jul
    assert us.advance(D(2024, 3, 28), 1) == D(2024, 4, 1)  # skips Good Friday + weekend
    assert us.advance(D(2024, 3, 30), 0) == D(2024, 4, 1)


def test_pluggable_and_unknown_calendar():
    class Mars(Calendar):
        name = "MARS"

        def _holidays(self, year):
            return frozenset({D(year, 3, 3)})

    register_calendar("MARS", Mars)
    assert not get_calendar("mars").is_business_day(D(2025, 3, 3))
    with pytest.raises(UnknownCalendar):
        get_calendar("XX")


def test_add_months_eom_and_no_drift():
    assert add_months(D(2023, 2, 28), 6, eom=True) == D(2023, 8, 31)
    assert add_months(D(2023, 2, 28), 6, eom=False) == D(2023, 8, 28)
    assert add_months(D(2024, 1, 31), 1) == D(2024, 2, 29)
    g = QuasiGrid(D(2030, 8, 31), 6, False)
    assert [g.date_at(k) for k in (-1, -2, -3)] == [D(2030, 2, 28), D(2029, 8, 31), D(2029, 2, 28)]


def test_invalid_dates_typed():
    for s in ("2023-02-29", "2024-02-30", "2024-13-01", "garbage"):
        with pytest.raises(InvalidDate):
            parse_date(s)


def test_backward_short_first_stub():
    s = generate_schedule(D(2024, 3, 10), D(2026, 1, 15), 6, Stub.SHORT_FIRST, False)
    assert s.dates == (D(2024, 3, 10), D(2024, 7, 15), D(2025, 1, 15), D(2025, 7, 15), D(2026, 1, 15))
    assert s.regular == (False, True, True, True)


def test_backward_long_first_stub():
    s = generate_schedule(D(2024, 3, 10), D(2026, 1, 15), 6, Stub.LONG_FIRST, False)
    assert s.dates == (D(2024, 3, 10), D(2025, 1, 15), D(2025, 7, 15), D(2026, 1, 15))
    assert s.regular == (False, True, True)


def test_forward_short_and_long_last():
    s = generate_schedule(D(2024, 1, 15), D(2025, 3, 1), 6, Stub.SHORT_LAST, False)
    assert s.dates == (D(2024, 1, 15), D(2024, 7, 15), D(2025, 1, 15), D(2025, 3, 1))
    s = generate_schedule(D(2024, 1, 15), D(2025, 3, 1), 6, Stub.LONG_LAST, False)
    assert s.dates == (D(2024, 1, 15), D(2024, 7, 15), D(2025, 3, 1))


def test_eom_roll_schedule():
    s = generate_schedule(D(2023, 2, 28), D(2025, 2, 28), 6, Stub.SHORT_FIRST, True)
    assert s.dates == (D(2023, 2, 28), D(2023, 8, 31), D(2024, 2, 29), D(2024, 8, 31), D(2025, 2, 28))
    assert all(s.regular)


def test_no_stub_and_one_day_stub():
    s = generate_schedule(D(2024, 1, 15), D(2025, 1, 15), 6, Stub.SHORT_FIRST, False)
    assert s.dates == (D(2024, 1, 15), D(2024, 7, 15), D(2025, 1, 15))
    s = generate_schedule(D(2024, 1, 14), D(2025, 1, 15), 6, Stub.SHORT_FIRST, False)
    assert s.dates[:2] == (D(2024, 1, 14), D(2024, 1, 15))


def test_schedule_rejects_inverted_dates():
    with pytest.raises(InvalidTermSheet):
        generate_schedule(D(2025, 1, 1), D(2025, 1, 1), 6, Stub.SHORT_FIRST, False)
