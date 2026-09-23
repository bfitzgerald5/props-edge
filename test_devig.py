import math
from src.devig import (american_to_implied, american_to_decimal,
                       devig_proportional, devig_shin)


def test_american_to_implied():
    assert abs(american_to_implied(-110) - 0.5238) < 1e-3
    assert abs(american_to_implied(+100) - 0.5) < 1e-9
    assert abs(american_to_implied(+150) - 0.4) < 1e-9


def test_decimal_conversion():
    assert abs(american_to_decimal(+100) - 2.0) < 1e-9
    assert abs(american_to_decimal(-110) - 1.9091) < 1e-3


def test_devig_sums_to_one():
    o, u = devig_proportional(-110, -110)
    assert abs(o + u - 1.0) < 1e-12
    assert abs(o - 0.5) < 1e-9


def test_shin_sums_to_one_and_removes_vig():
    o, u = devig_shin(-120, +100)   # lopsided, has vig
    assert abs(o + u - 1.0) < 1e-6
    # fair over prob should sit below the vig-inflated implied prob
    assert o < american_to_implied(-120)


def test_shin_no_vig_passthrough():
    # If the two sides already sum to <=1, Shin should defer to proportional
    o, u = devig_shin(+120, +120)
    assert abs(o + u - 1.0) < 1e-9
