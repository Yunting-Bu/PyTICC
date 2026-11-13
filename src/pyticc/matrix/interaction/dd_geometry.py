"""Closed angular integrals of the unexpanded displaced point-dipole tensor."""

from functools import cache
from math import factorial

import numpy as np
import sympy as sp
from numpy.typing import NDArray

_X, _Z = sp.symbols("x z", real=True)


@cache
def _rotor_polynomial(j: int, m: int, omega: int) -> tuple:
    """Return exact half-angle powers, polynomial and normalized Wigner-d prefactor."""
    if j < 0 or abs(m) > j or abs(omega) > j or (j - m) % 2 or (j - omega) % 2:
        raise ValueError("Invalid doubled Wigner-d indices")
    if m >= abs(omega):
        a, b, phase = m, omega, 1
    elif omega >= abs(m):
        a, b, phase = omega, m, 1 if ((m - omega) // 2) % 2 == 0 else -1
    elif -m >= abs(omega):
        a, b, phase = -m, -omega, 1 if ((m - omega) // 2) % 2 == 0 else -1
    else:
        a, b, phase = -omega, -m, 1
    alpha, beta, degree = (a - b) // 2, (a + b) // 2, (j - a) // 2
    norm = sp.sqrt(sp.Rational((j + 1) * factorial((j + a) // 2) * factorial((j - a) // 2), 2 * factorial((j + b) // 2) * factorial((j - b) // 2)))
    return alpha, beta, sp.jacobi(degree, alpha, beta, _X), phase * (-1) ** alpha * norm


@cache
def _moment(n: int):
    r"""Return exact integral of x^n/(1+z^2+2zx)^(5/2) for |z|<1.

    Formula:
        I_n(z)=2/(2z)^(n+1) sum_(k=0)^n binom(n,k)(-1-z^2)^(n-k)
          [(1+z)^(2k-3)-(1-z)^(2k-3)]/(2k-3).
        It follows by u=sqrt(1+z^2+2zx); the endpoints are 1-z,1+z.
        x,z are dimensionless. Cancellation is performed exactly in SymPy,
        never by subtracting nearly equal floating-point endpoint powers.

    Inputs:
        n: int - nonnegative polynomial degree

    Returns:
        moment: SymPy expression - exact rational function of z
    """
    return sp.cancel(
        sum(
            sp.binomial(n, k) * (-1 - _Z**2) ** (n - k) * ((1 + _Z) ** (2 * k - 3) - (1 - _Z) ** (2 * k - 3)) / sp.Integer(2 * k - 3)
            for k in range(n + 1)
        )
        * 2
        / (2 * _Z) ** (n + 1)
    )


@cache
def point_tensor_coefficients(two_j_bra: int, two_m_bra: int, two_j_ket: int, two_m_ket: int, two_omega: int, q: int) -> tuple[float, ...]:
    r"""Integrate a displaced rank-two geometry tensor exactly over rotor angles.

    Formula:
        G(R,d)=int_(-1)^1 dx dtilde^(j')_(m',Omega)(acos x)
                 dtilde^j_(m,Omega)(acos x) C_(2q)(s)/|s|^3
              =R^(-3) sum_n a_n (d/R)^n,
        s=R zhat+d n(theta,phi), m'=m+q, phi=0 in the polar integral.
        The azimuthal integral has already imposed m'=m+q. C is Racah
        normalized; dtilde=sqrt[(2j+1)/2]d is normalized over dx.
        Nuclear/spin matrix elements are not part of this function.

        With z=d/R, the q=0 numerator is
        (2-z^2+4zx+3z^2 x^2)/2; q=+/-1 gives
        -sign(q)sqrt(3/2)z(1+zx)sqrt(1-x^2); q=+/-2 gives
        sqrt(3/8)z^2(1-x^2). All share (1+z^2+2zx)^(-5/2).
        Products of half-angle Wigner polynomials and the numerator reduce
        to a finite polynomial in x. Its moments are integrated by _moment;
        exact algebra removes all endpoint cancellations. The resulting
        finite polynomial in z is the COMPLETE angular matrix element for
        |d|<R: no potential/multipole expansion or angular-rank cutoff is used.

    Inputs:
        two_j_bra,two_m_bra,two_j_ket,two_m_ket,two_omega: int - doubled
            rotor angular momenta/projections; electronic Omega is unchanged
        q: int - spherical geometry component, -2..2

    Returns:
        coefficients: tuple[float,...] - ascending powers of d/R, real
            dimensionless coefficients; G has units bohr^-3
    """
    if q not in range(-2, 3):
        raise ValueError("Geometry rank-two component must be -2..2")
    if two_m_bra - two_m_ket != 2 * q:
        return (0.0,)
    a, b, p, c = _rotor_polynomial(two_j_bra, two_m_bra, two_omega)
    aa, bb, pp, cc = _rotor_polynomial(two_j_ket, two_m_ket, two_omega)
    power_s, power_c = a + aa + abs(q), b + bb + abs(q)
    if power_s % 2 or power_c % 2:
        raise ValueError("Rotor/geometry azimuth selection produced noninteger half-angle powers")
    polynomial = sp.expand(p * pp * ((1 - _X) / 2) ** (power_s // 2) * ((1 + _X) / 2) ** (power_c // 2) * 2 ** abs(q))
    if q == 0:
        polynomial *= (2 - _Z**2 + 4 * _Z * _X + 3 * _Z**2 * _X**2) / 2
        factor = c * cc
    elif abs(q) == 1:
        polynomial *= _Z * (1 + _Z * _X)
        factor = -sp.sign(q) * sp.sqrt(sp.Rational(3, 2)) * c * cc
    else:
        polynomial *= _Z**2
        factor = sp.sqrt(sp.Rational(3, 8)) * c * cc
    polar = sp.Poly(sp.expand(polynomial), _X)
    integrated = sp.cancel(sum(coefficient * _moment(power[0]) for power, coefficient in polar.terms()))
    result = sp.Poly(integrated, _Z)
    coefficients = [0.0] * (int(result.degree()) + 1) if not result.is_zero else [0.0]
    for (power,), coefficient in result.terms():
        coefficients[power] = float(sp.N(coefficient * factor, 18))
    return tuple(coefficients)


def point_tensor_integral(
    R: float | NDArray[np.float64],
    d: float | NDArray[np.float64],
    two_j_bra: int,
    two_m_bra: int,
    two_j_ket: int,
    two_m_ket: int,
    two_omega: int,
    q: int,
) -> NDArray[np.float64]:
    r"""Evaluate the closed rotor matrix element of C_(2q)(R zhat+d n)/s^3.

    Formula:
        G(R,d)=R^(-3) polynomial(d/R), with all polynomial coefficients
        obtained by exact finite angular integration in point_tensor_coefficients.
        This formula requires R>|d|, i.e. the source is outside the target
        nuclear site's orientation sphere. No long-range truncation is made.

    Inputs:
        R,d: scalar or broadcastable arrays - positive separation and signed
            site displacement in bohr
        two_j_bra,two_m_bra,two_j_ket,two_m_ket,two_omega: int - doubled rotor labels
        q: int - spherical geometry component, -2..2

    Returns:
        element: array - real bohr^-3 values, broadcast shape of R,d
    """
    radial, offset = np.broadcast_arrays(np.asarray(R, dtype=float), np.asarray(d, dtype=float))
    if not np.all(np.isfinite(radial)) or not np.all(np.isfinite(offset)) or np.any(radial <= abs(offset)):
        raise ValueError("Point DD angular formula requires finite R>|d| at every vibrational node")
    coeff = point_tensor_coefficients(two_j_bra, two_m_bra, two_j_ket, two_m_ket, two_omega, q)
    return np.polynomial.polynomial.polyval(offset / radial, coeff) / radial**3
