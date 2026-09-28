import numpy as np
import pytest
from emg import study


def calibration():
    return np.repeat(np.eye(4) + 0.1, 10, axis=0), np.repeat(np.arange(4), 10)


def test_online_causal_and_recovery():
    x, y = calibration()
    a = study.Controller(x, y)
    b = study.Controller(x, y)
    for row in x:
        assert a.step(row) == b.step(row)
    for i in range(480):
        a.step(x[i % 40] * 0.5)
    assert a.gain == pytest.approx(0.5, abs=0.02)
    assert b.gain == pytest.approx(1)
    for invalid in [np.zeros(2), np.full(4, np.nan)]:
        with pytest.raises(ValueError):
            a.step(invalid)


def test_heldout_stream():
    x, y = calibration()
    a, b = study.stream(x, y, 12)
    assert a.shape == (2400, 4)
    np.testing.assert_array_equal(np.bincount(b), [600] * 4)
    np.testing.assert_allclose(a, x[b * 10])


def test_hand_grips():
    from emg.visual import Hand

    hand = Hand()
    poses = [hand.move(i) for i in range(4)]
    assert all(np.isfinite(p).all() for p in poses)
    assert np.linalg.norm(poses[1] - poses[0]) > 0.02
    assert not np.allclose(poses[2], poses[3])


def test_missing_class():
    x, y = calibration()
    with pytest.raises(ValueError):
        study.Controller(x[:-10], y[:-10])


def test_incomplete_final_row():
    row = b"1\t" + b"2\t" * 8 + b"1\n"
    x, y = study.windows(b"header\n" + row * 25 + b"251\t" + row[2:] + b"290\t2")
    np.testing.assert_allclose(x, np.full((1, 8), 2.0))
    assert y.tolist() == [0]


def test_sensor_and_calibration():
    from emg.live import parse, calibrate

    assert parse(b"512\r\n") == 512
    for bad in (b"", b"bad", b"1024", b"-1"):
        with pytest.raises(ValueError):
            parse(bad)
    with pytest.raises(ValueError):
        calibrate(np.ones((4, 8)))
    model = calibrate(np.repeat([[20], [100], [300], [500]], 8, axis=1))
    assert model.step(np.array([300])) == (2, 2, 2)
