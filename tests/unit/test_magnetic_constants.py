"""Tests for magnetic-field constants, unit conversions, and Zeeman parameter tables."""

from pathlib import Path

import numpy as np
import pytest

import pyticc as ticc


def _check_magnetic_field_unit_round_trips_and_constants() -> None:
    value = -3.4567e-4
    for unit in ("au", "T", "G", "mT", "kG"):
        converted = ticc.magnetic_field_to_au(value, unit)
        assert ticc.magnetic_field_from_au(converted, unit) == pytest.approx(value, rel=0.0, abs=1e-15)
    assert ticc.magnetic_field_to_au(1.0, "T") == pytest.approx(1.0 / 2.35051756758e5, rel=1e-15)
    assert ticc.magnetic_field_to_au(1.0, "kG") == pytest.approx(100.0 * ticc.magnetic_field_to_au(1.0, "mT"), rel=1e-15)
    assert ticc.magnetic_field_to_au(1.0, "G") == pytest.approx(1e-4 * ticc.magnetic_field_to_au(1.0, "T"), rel=1e-15)
    assert ticc.AU2TESLA * ticc.TESLA2AU == pytest.approx(1.0, rel=1e-15)
    assert ticc.AU2GAUSS * ticc.GAUSS2AU == pytest.approx(1.0, rel=1e-15)

    one_tesla_cm = ticc.BOHR_MAGNETON_AU * ticc.magnetic_field_to_au(1.0, "T") * ticc.AU2CM
    assert one_tesla_cm == pytest.approx(0.46686448, rel=1e-6)
    assert ticc.NUCLEAR_MAGNETON_AU / ticc.BOHR_MAGNETON_AU == pytest.approx(1.0 / ticc.PROTON_ELECTRON_MASS_RATIO, rel=1e-15)
    assert ticc.BOHR_MAGNETON_AU == 0.5
    assert ticc.G_ELECTRON_FREE == pytest.approx(2.00231930436256, rel=1e-15)
    for bad in (True, np.nan, np.inf):
        with pytest.raises(ValueError):
            ticc.magnetic_field_to_au(bad)
    with pytest.raises(ValueError):
        ticc.magnetic_field_to_au(1.0, "invalid")


def _check_zeeman_csv_loading_defaults_and_validation(tmp_path: Path) -> None:
    csv_path = tmp_path / "zeeman.csv"
    csv_path.write_text(
        "# vibrationally resolved constants\nv,site,constant,value\n1,all,g_r,1.2e-3\n0,,g_L,1.01\n0,1,g_I,5.58569\n0,2,g_I,0.001\n1,all,g_S,2.0023\n"
    )
    table = ticc.load_zeeman_constants_csv(csv_path)
    assert table.vibrational_levels == (0, 1)
    c0 = table.for_v(0)
    assert c0.g_L == pytest.approx(1.01)
    assert c0.g_r == 0.0
    assert c0.g_I == pytest.approx((5.58569, 0.001))
    c1 = table.for_v(1)
    assert c1.g_r == pytest.approx(1.2e-3)
    assert c1.g_I == (0.0, 0.0)
    with pytest.raises(ValueError):
        table.for_v(2)

    atom = ticc.AtomZeemanConstants()
    assert atom.g_L == 1.0 and atom.g_I == 0.0
    diatom = ticc.DiatomZeemanConstants.closed_shell(g_r=2e-4, g_I=(1.0, 0.0))
    assert diatom.g_l == diatom.g_l_prime == diatom.g_r_e_prime == 0.0
    with pytest.raises(ValueError):
        ticc.AtomZeemanConstants(g_S=np.nan)
    with pytest.raises(ValueError):
        ticc.DiatomZeemanConstants(g_I=(0.0,))  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        ticc.DiatomZeemanConstantsTable(((0, atom),))  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ticc.DiatomZeemanConstantsTable(((1, diatom), (0, diatom)))

    duplicate = tmp_path / "duplicate.csv"
    duplicate.write_text("v,site,constant,value\n0,all,g_r,1e-3\n0,all,g_r,2e-3\n")
    with pytest.raises(ValueError, match="duplicate"):
        ticc.load_zeeman_constants_csv(duplicate)
    bad_site = tmp_path / "bad_site.csv"
    bad_site.write_text("v,site,constant,value\n0,1,g_r,1e-3\n")
    with pytest.raises(ValueError):
        ticc.load_zeeman_constants_csv(bad_site)
    bad_value = tmp_path / "bad_value.csv"
    bad_value.write_text("v,site,constant,value\n0,all,g_r,nan\n")
    with pytest.raises(ValueError):
        ticc.load_zeeman_constants_csv(bad_value)
    bad_header = tmp_path / "bad_header.csv"
    bad_header.write_text("v,constant,value\n0,g_r,1e-3\n")
    with pytest.raises(ValueError):
        ticc.load_zeeman_constants_csv(bad_header)
    empty = tmp_path / "empty.csv"
    empty.write_text("v,site,constant,value\n")
    with pytest.raises(ValueError):
        ticc.load_zeeman_constants_csv(empty)


def check_magnetic_constants_and_zeeman_tables(tmp_path: Path) -> None:
    _check_magnetic_field_unit_round_trips_and_constants()
    _check_zeeman_csv_loading_defaults_and_validation(tmp_path)
