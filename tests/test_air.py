import numpy as np
from pytest import approx, raises

from geometry import Air


def test_isa_matches_the_standard_table():
    # ISA: h (m), T (K), p (Pa), rho (kg/m^3)
    for h, T, p, rho in ((0, 288.15, 101325, 1.2250), (4000, 262.15, 61640, 0.8191),
                         (6000, 249.15, 47181, 0.6597), (15000, 216.65, 12045, 0.1937)):  # fmt: skip
        a = Air.isa(h)
        assert a.T[0] == approx(T, abs=0.01)
        assert a.P[0] == approx(p, rel=2e-4)
        assert a.rho[0] == approx(rho, rel=2e-4)


def test_isa_is_vectorised_and_takes_a_temperature_offset():
    a = Air.isa(np.array([0.0, 4000.0]), temperature_offset=10.0)
    assert len(a) == 2
    assert a.T == approx([298.15, 272.15])
    assert a.P[0] == approx(101325)
    assert a.P[1] > Air.isa(4000).P[0]  # warm air: more pressure aloft
    assert a.rho[1] < Air.isa(4000).rho[0]


def test_isa_stops_at_20km():
    with raises(ValueError):
        Air.isa(21000)
