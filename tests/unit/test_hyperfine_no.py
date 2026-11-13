from pathlib import Path

import numpy as np
import pytest

from pyticc.constants import AU2MHZ
from pyticc.fine_structure import load_fs_constants_csv
from tests.hyperfine_models import no_benchmark_rows, no_level_rows, no_monomer

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def benchmark_rows() -> list[dict]:
    rows = no_benchmark_rows()
    assert len(rows) == 24
    return rows


@pytest.mark.parametrize("case", ["b_c", "a", "eQq0", "cI", "eQq2", "d"])
def test_no_matches_published_duo_and_pgopher_frequencies(benchmark_rows: list[dict], case: str) -> None:
    selected = [row for row in benchmark_rows if row["case"] == case]
    assert len(selected) == 4
    np.testing.assert_allclose([r["calculated_MHz"] for r in selected], [r["duo_MHz"] for r in selected], rtol=0, atol=2e-5)
    np.testing.assert_allclose([r["calculated_MHz"] for r in selected], [r["pgopher_MHz"] for r in selected], rtol=0, atol=6e-5)


def test_physical_no_j_half_matches_independent_case_a_projection() -> None:
    rows = no_level_rows(no_monomer(1))
    assert len(rows) == 4
    a, bF, c, d, cI = 84.20305, 22.3955, -58.8904, 112.60432, 0.012293
    for row in rows:
        # In the j=1/2 manifold: L=(2/3)j, S=-(1/3)j,
        # axial dipole=-(2/3)j, D=-(2 epsilon/3)j, and quadrupole=0.
        projected = 2 * a / 3 - bF / 3 - 2 * c / 9 + cI - 2 * row["epsilon"] * d / 3
        scalar = -1.0 if row["two_f"] == 1 else 0.5
        assert row["shift_MHz"] == pytest.approx(projected * scalar, rel=0, abs=2e-10)


def test_no_low_f_angular_space_is_complete_at_j_max_seven_halves() -> None:
    first, second = no_monomer(7), no_monomer(9)
    assert len(first.blocks) == len(second.blocks) == 6
    assert sum(b.energies.size for b in first.blocks) == 28
    for left, right in zip(first.blocks, second.blocks, strict=True):
        assert left.coupled_states == right.coupled_states
        np.testing.assert_array_equal(left.relative_energies, right.relative_energies)
    assert len(no_level_rows(first)) == 16


@pytest.mark.parametrize("v", range(4))
def test_existing_arno_constants_follow_the_cited_dunham_coefficients(v: int) -> None:
    table = load_fs_constants_csv(ROOT / "example/ArNO_3D_2Pi/constant_2Pi_NO.csv")
    constants = table.for_v(v)
    x = v + 0.5
    expected = {
        "A": 3695477.03 - 7335.247 * x,
        "B": 51111.1842 - 526.7633 * x,
        "gamma": -193.40 + 7.4763 * x,
        "P": 350.60629 - 0.40350 * x,
        "Q": 2.844711 - 0.044282 * x,
    }
    for name, value in expected.items():
        assert getattr(constants, name) * AU2MHZ == pytest.approx(value, rel=2e-15, abs=2e-9)
    assert constants.A > 0
