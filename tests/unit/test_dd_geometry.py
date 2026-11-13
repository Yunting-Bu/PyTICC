import numpy as np
import pytest
from scipy.special import sph_harm_y

from pyticc.basis.angle import gauss_legendre_dvr, norm_reduced_wigner_d_half
from pyticc.matrix.interaction.dd_geometry import point_tensor_coefficients, point_tensor_integral


@pytest.mark.parametrize(
    "quantum",
    [
        (0, 0, 0, 0, 0, 0),
        (2, 0, 0, 0, 0, 0),
        (2, 2, 0, 0, 0, 1),
        (4, -4, 0, 0, 0, -2),
        (3, 1, 1, 1, 1, 0),
        (5, 3, 3, 1, 1, 1),
        (7, -1, 5, 3, 3, -2),
        (9, 1, 7, 1, 1, 0),
        (12, 4, 10, 2, 0, 1),
    ],
)
@pytest.mark.parametrize("offset", [-0.7, 0.0, 0.7])
def test_exact_point_tensor_integral_matches_direct_geometry_quadrature(quantum, offset):
    x, w = gauss_legendre_dvr(-1.0, 1.0, 160)
    theta = np.arccos(x)
    jp, mp, j, m, omega, q = quantum
    left = norm_reduced_wigner_d_half(jp, mp, omega, theta)
    right = norm_reduced_wigner_d_half(j, m, omega, theta)
    for R in (1.1, 4.5, 40.0):
        sx = offset * np.sin(theta)
        sz = R + offset * x
        radius = np.sqrt(sx * sx + sz * sz)
        angles = np.arccos(sz / radius)
        phi = np.where(sx >= 0.0, 0.0, np.pi)
        geometry = np.sqrt(4 * np.pi / 5) * sph_harm_y(2, q, angles, phi) / radius**3
        expected = np.sum(w * left * right * geometry)
        actual = point_tensor_integral(R, offset, *quantum)
        np.testing.assert_allclose(actual, expected, atol=8e-14, rtol=5e-11)


def test_exact_long_range_conversion_geometry_has_no_endpoint_cancellation():
    coeff = point_tensor_coefficients(2, 0, 0, 0, 0, 0)
    np.testing.assert_array_equal(coeff, (0.0, -np.sqrt(3)))
    R = np.array([10.0, 1e3, 1e8])
    value = point_tensor_integral(R, 0.7, 2, 0, 0, 0, 0, 0)
    np.testing.assert_allclose(value, -np.sqrt(3) * 0.7 / R**4, rtol=3e-16, atol=0)


def test_point_tensor_domain_and_azimuth_selection():
    assert point_tensor_coefficients(2, 2, 0, 0, 0, 0) == (0.0,)
    with pytest.raises(ValueError, match="R>"):
        point_tensor_integral(0.7, 0.7, 0, 0, 0, 0, 0, 0)
