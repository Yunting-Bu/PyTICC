import pytest

import pyticc as ticc


def test_dipole_units() -> None:
    assert ticc.dipole_from_au(1.0) == ticc.AU2D == 2.541746
    assert ticc.dipole_to_au(1.0) == ticc.D2AU
    assert ticc.dipole_to_au(0.159) == 0.159 / 2.541746
    assert ticc.dipole_to_au(-0.25, "au") == ticc.dipole_from_au(-0.25, "au") == -0.25

    for unit in ("D", "Debye", "debye"):
        for value in (-0.159, 0.0, 0.159):
            mu = ticc.dipole_to_au(value, unit)
            assert mu == pytest.approx(value * ticc.D2AU)
            assert ticc.dipole_from_au(mu, unit) == pytest.approx(value)

    for convert in (ticc.dipole_to_au, ticc.dipole_from_au):
        for value in (True, float("inf"), float("nan")):
            with pytest.raises(ValueError, match="finite"):
                convert(value)
        with pytest.raises(ValueError, match="Unsupported dipole unit"):
            convert(1.0, "kV/cm")
