from src.kelly import kelly_fraction, stake
from src.devig import american_to_decimal


def test_kelly_positive_edge():
    # p=0.55 at even money (+100, dec 2.0): f* = (1*0.55 - 0.45)/1 = 0.10
    assert abs(kelly_fraction(0.55, 2.0) - 0.10) < 1e-9


def test_kelly_no_bet_on_negative_edge():
    assert kelly_fraction(0.45, 2.0) == 0.0


def test_stake_capped():
    # Big edge would want a huge Kelly, but cap holds it to max_stake_frac.
    s = stake(0.90, +100, bankroll=1000, kelly_frac=1.0, max_stake_frac=0.02)
    assert s == 20.0  # 2% of 1000


def test_fractional_kelly():
    s = stake(0.55, +100, bankroll=1000, kelly_frac=0.25, max_stake_frac=0.5)
    # quarter of 0.10 Kelly = 0.025 -> $25
    assert abs(s - 25.0) < 1e-6
