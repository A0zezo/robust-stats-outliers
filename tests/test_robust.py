import numpy as np, pytest
from robust import flag_outliers, huber_mean, iqr_fences, mad, robust_z, trimmed_mean

CLEAN = np.linspace(40, 60, 50)
DATA = np.r_[CLEAN, [150.0, -20.0]]

def test_mad_zero_for_constant():
    assert mad([5, 5, 5]) == 0.0
    assert robust_z([5, 5, 5]).sum() == 0.0

def test_robust_z_flags_outlier():
    z = robust_z(DATA)
    assert z[-2] > 3.5 and z[-1] < -3.5 and np.abs(z[:-2]).max() < 3.5

def test_iqr_fences_bracket_clean():
    lo, hi = iqr_fences(CLEAN)
    assert lo < CLEAN.min() and hi > CLEAN.max()

def test_iqr_flags_planted():
    fl = flag_outliers(DATA, "iqr")
    assert fl[-2] and fl[-1] and fl[:-2].sum() == 0

def test_trimmed_mean_robust_to_outliers():
    t = trimmed_mean(DATA, 0.05)
    assert 40 <= t <= 60                                  # stays inside the clean range
    assert abs(t - np.median(DATA)) < abs(DATA.mean() - np.median(DATA))

def test_trimmed_mean_invalid():
    with pytest.raises(ValueError):
        trimmed_mean(DATA, 0.6)

def test_huber_closer_to_truth_than_mean():
    rng = np.random.default_rng(1)
    d = np.r_[rng.normal(0, 1, 200), [50.0] * 5]
    assert abs(huber_mean(d) - 0) < abs(d.mean() - 0)

def test_unknown_method():
    with pytest.raises(ValueError):
        flag_outliers(DATA, "magic")
