"""Small cases that can be checked by hand:  pytest"""
import numpy as np

from activity import DAY, activity, later_return, normal_volume, rolling_median, usual_shares


def test_normal_weights_yesterday_most():
    volume = np.zeros((9, DAY))
    volume[7, 0] = 28.0                                  # only day 7 traded
    normal = normal_volume(volume)
    assert np.isnan(normal[:7]).all() and normal[7] == 0
    assert np.isclose(normal[8], 7.0)                    # yesterday has weight 7 of 28


def test_steady_volume_is_activity_one():
    volume = np.ones((40, DAY))
    assert np.allclose(activity(volume, normal_volume(volume))[7:], 1)
    assert np.allclose(activity(volume, normal_volume(volume), usual_shares(volume))[28:], 1)


def test_seasonal_ignores_a_daily_rush_hour_but_flat_does_not():
    volume = np.ones((40, DAY)); volume[:, :60] = 5
    normal = normal_volume(volume)
    assert activity(volume, normal)[30, 0, 59] > 4
    assert np.isclose(activity(volume, normal, usual_shares(volume))[30, 0, 59], 1)


def test_no_look_ahead():
    rng = np.random.default_rng(0)
    volume = rng.uniform(1, 2, (40, DAY)); future = volume.copy()
    future[30, 60:] = 99; future[31:] = 99               # change everything after minute 59 of day 30
    for shares in (None, usual_shares):
        a, b = (activity(v, normal_volume(v), shares and shares(v)) for v in (volume, future))
        assert np.allclose(a[28:30], b[28:30]) and np.allclose(a[30, 0, :60], b[30, 0, :60])


def test_median_restarts_each_session():
    x = np.array([[1.0, 1, 1], [9, 9, 9]])
    assert (rolling_median(x, 3) == x).all()


def test_entry_is_one_full_minute_after_the_signal():
    price = np.exp(np.arange(10) / 1e4)
    price[:4] = 1e9                                      # signal minute 2 ends at 3, so entry is at 4
    assert np.isclose(later_return(price, np.array([2]), 3)[0], 3)
