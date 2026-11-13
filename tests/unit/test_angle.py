import numpy as np
import pytest
from scipy.special import roots_legendre

from pyticc.basis.angle import gauss_legendre_dvr, norm_YjK, norm_YjK_table


def test_gauss_legendre_dvr_matches_full_interval_rule() -> None:
    grids, weights = gauss_legendre_dvr(-2.0, 3.0, 7)
    reference_grids, reference_weights = roots_legendre(7)

    np.testing.assert_allclose(grids, 0.5 + 2.5 * reference_grids)
    np.testing.assert_allclose(weights, 2.5 * reference_weights)


def test_gauss_legendre_dvr_symmetry_retains_half_of_double_order_rule() -> None:
    grids, weights = gauss_legendre_dvr(-1.0, 1.0, 6, symmetry=True)
    full_grids, full_weights = roots_legendre(12)

    np.testing.assert_allclose(grids, full_grids[:6])
    np.testing.assert_allclose(weights, 2.0 * full_weights[:6])
    np.testing.assert_allclose(np.sum(weights * grids**4), 2.0 / 5.0)


@pytest.mark.parametrize("bounds", [(0.0, 0.0), (1.0, -1.0), (np.nan, 1.0)])
def test_gauss_legendre_dvr_rejects_invalid_bounds(bounds: tuple[float, float]) -> None:
    with pytest.raises(ValueError, match="bounds"):
        gauss_legendre_dvr(*bounds, 4)


def test_gauss_legendre_dvr_rejects_nonpositive_size() -> None:
    with pytest.raises(ValueError, match="positive"):
        gauss_legendre_dvr(-1.0, 1.0, 0)


@pytest.mark.parametrize("K", [0, 1, -1, 3, -3, 8, 32])
def test_legendre_table_matches_individual_degrees_and_phase(K: int) -> None:
    x = np.concatenate(([-1.0, 1.0], np.linspace(-0.9999, 0.9999, 70))).reshape(8, 9)
    values = norm_YjK_table(120, K, x)

    assert values.shape == (8, 9, 121)
    np.testing.assert_array_equal(values[..., : abs(K)], 0.0)
    for j in range(abs(K), 121):
        np.testing.assert_allclose(values[..., j], norm_YjK(j, K, x), rtol=2e-11, atol=2e-12)
    np.testing.assert_allclose(norm_YjK_table(120, K, 0.3), norm_YjK_table(120, K, [0.3])[0], atol=0.0)


@pytest.mark.parametrize("K", [0, 7, 90, 180])
def test_legendre_table_high_degree_orthonormality(K: int) -> None:
    x, weights = roots_legendre(240)
    values = norm_YjK_table(200, K, x)[:, K:]

    assert np.all(np.isfinite(values))
    np.testing.assert_allclose(values.T @ (weights[:, None] * values), np.eye(201 - K), rtol=0.0, atol=2e-11)


@pytest.mark.parametrize("x", [[1.01], [-1.01], [np.nan], [np.inf], [0.2 + 0.1j]])
def test_legendre_table_rejects_invalid_cosines(x) -> None:
    with pytest.raises(ValueError, match="cosines"):
        norm_YjK_table(5, 0, x)


def test_legendre_table_rejects_order_above_jmax() -> None:
    with pytest.raises(ValueError, match="jmax"):
        norm_YjK_table(2, 3, [0.0])
