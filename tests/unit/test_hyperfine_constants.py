from pathlib import Path

import numpy as np
import pytest

from pyticc.constants import HZ2AU, KHZ2AU, MHZ2AU
from pyticc.hyperfine_structure import HFSConstants, HFSConstantsTable, NuclearSpinSpec, load_hfs_constants_csv


def test_hyperfine_constants_mixed_units_and_site_pair_designations(tmp_path: Path) -> None:
    path = tmp_path / "hfs.csv"
    path.write_text(
        "# isotope and tensor conventions are explicit\nv,nucleus,constant,value,unit\n"
        "1,2,fermi,-2,MHz\n0,1,spin_rotation,-113.920,kHz\n0,2,spin_rotation,-113920,Hz\n"
        "0,pair,spin_spin_dipole,288.219689455,kHz\n",
    )
    table = load_hfs_constants_csv(path)
    np.testing.assert_allclose(table.for_v(0).spin_rotation, [-113.920 * KHZ2AU, -113920 * HZ2AU], rtol=2e-15)
    assert table.for_v(0).spin_spin_dipole == pytest.approx(288.219689455 * KHZ2AU, rel=1e-15, abs=0)
    assert table.for_v(1).fermi == (0.0, -2 * MHZ2AU)
    with pytest.raises(ValueError, match="v=2"):
        table.for_v(2)


@pytest.mark.parametrize("unit", ["au", "cm-1", "Hz", "kHz", "MHz", "GHz"])
def test_hyperfine_constants_unit_constructor(unit: str) -> None:
    from pyticc.constants import energy_to_au

    constants = HFSConstants.from_unit(unit, orbital=(1.0, 2.0), spin_spin_scalar=3.0)
    factor = energy_to_au(1.0, unit)
    assert constants.orbital == (factor, 2 * factor)
    assert constants.spin_spin_scalar == 3 * factor


@pytest.mark.parametrize(
    "row",
    [
        "0,1,bad,1,kHz\n",
        "0,pair,fermi,1,kHz\n",
        "0,1,spin_spin_scalar,1,kHz\n",
        "0,1,fermi,1,bad\n",
        "0,1,fermi,nan,kHz\n",
        "-1,1,fermi,1,kHz\n",
        "0,1,fermi,1,kHz\n0,1,fermi,2,kHz\n",
    ],
)
def test_hyperfine_csv_rejects_bad_data(tmp_path: Path, row: str) -> None:
    path = tmp_path / "bad.csv"
    path.write_text("v,nucleus,constant,value,unit\n" + row)
    with pytest.raises(ValueError):
        load_hfs_constants_csv(path)


@pytest.mark.parametrize("spins", [(-1, 1), (0.5, 1), (True, 1), (1,)])
def test_nuclear_configuration_rejects_invalid_twice_spins(spins: tuple) -> None:
    with pytest.raises(ValueError):
        NuclearSpinSpec(spins)


def test_equal_spins_do_not_automatically_impose_exchange_statistics() -> None:
    unrestricted = NuclearSpinSpec((1, 1))
    assert all(unrestricted.allows(total, parity) for total in (0, 2) for parity in (-1, 1))
    selected = NuclearSpinSpec((1, 1), exchange_parity=-1)
    assert selected.allows(0, 1) and selected.allows(2, -1)
    assert not selected.allows(0, -1) and not selected.allows(2, 1)
    with pytest.raises(ValueError):
        NuclearSpinSpec((2, 1), exchange_parity=1)
    with pytest.raises(ValueError):
        HFSConstants(fermi=(float("nan"), 0.0))
    with pytest.raises(ValueError):
        HFSConstantsTable(((1, HFSConstants()), (0, HFSConstants())))
