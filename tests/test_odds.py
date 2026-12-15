"""nba_model.odds against worked examples (numbers checked by hand)."""

import pytest

from nba_model import odds

approx = lambda x: pytest.approx(x, abs=1e-6)  # noqa: E731


@pytest.mark.parametrize("american, decimal", [
    (-110, 1.909091), (+100, 2.0), (+150, 2.5), (-200, 1.5), (+130, 2.3), (-150, 1.666667),
])
def test_price_conversions_round_trip(american, decimal):
    assert odds.american_to_decimal(american) == approx(decimal)
    assert odds.decimal_to_american(odds.american_to_decimal(american)) == approx(american)


@pytest.mark.parametrize("bad", [0, 50, -99])
def test_invalid_american_price(bad):
    with pytest.raises(ValueError):
        odds.american_to_decimal(bad)


def test_standard_110_market():
    d = odds.american_to_decimal(-110)
    assert odds.implied_prob(d) == approx(0.523810)
    assert odds.overround([d, d]) == approx(0.047619)
    assert odds.no_vig([d, d]) == [approx(0.5), approx(0.5)]
    assert odds.no_vig([d, d], method="power") == [approx(0.5), approx(0.5)]


def test_multiplicative_no_vig_uneven_market():
    # -150 / +130: implied 0.6 and 0.434783, sum 1.034783 -> 0.579832 / 0.420168
    fav, dog = odds.american_to_decimal(-150), odds.american_to_decimal(130)
    p = odds.no_vig([fav, dog])
    assert p == [approx(0.579832), approx(0.420168)]
    assert odds.fair_decimal(p[1]) == approx(2.38)          # fair +138
    assert odds.decimal_to_american(odds.fair_decimal(p[1])) == approx(138.0)


def test_power_no_vig_takes_more_from_the_longer_price():
    fav, dog = odds.american_to_decimal(-150), odds.american_to_decimal(130)
    mult = odds.no_vig([fav, dog])
    power = odds.no_vig([fav, dog], method="power")
    assert sum(power) == approx(1.0)
    assert power[1] < mult[1]      # underdog fair probability lower under power
    assert power[0] > mult[0]


def test_three_way_market_sums_to_one():
    p = odds.no_vig([2.5, 3.4, 2.9])
    assert sum(p) == approx(1.0)


def test_no_vig_needs_every_outcome():
    with pytest.raises(ValueError):
        odds.no_vig([1.9])
    with pytest.raises(ValueError):
        odds.no_vig([1.9, 1.9], method="other")


def test_expected_value():
    assert odds.expected_value(0.45, 2.3) == approx(0.035)    # +130 with a 45% model probability
    assert odds.expected_value(0.5, odds.american_to_decimal(-110)) == approx(-0.045455)
    assert odds.expected_value(0.5, 2.0) == approx(0.0)


def test_closing_line_value():
    # Took +110 (2.10); market closed -120 / +100 -> no-vig 0.5217 / 0.4783 for our side.
    close_fair = odds.no_vig([odds.american_to_decimal(-120), odds.american_to_decimal(100)])[1]
    assert close_fair == approx(0.478261)
    assert odds.closing_line_value(2.10, close_fair) == approx(0.004348)
    # Took the same side at +100 when it closed at +110 / -130: negative CLV.
    close_fair2 = odds.no_vig([odds.american_to_decimal(110), odds.american_to_decimal(-130)])[0]
    assert odds.closing_line_value(2.0, close_fair2) < 0
