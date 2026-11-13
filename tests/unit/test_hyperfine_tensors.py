from functools import cache
from math import sqrt

import numpy as np
import pytest
from numpy.polynomial.legendre import leggauss
from sympy import Rational
from sympy.physics.wigner import clebsch_gordan, wigner_3j

from pyticc.basis.angle import norm_reduced_wigner_d_half
from pyticc.fine_structure import FSState
from pyticc.hyperfine_structure import NuclearSpinSpec, nuclear_pair_reduced_element, nuclear_reduced_element, rovibronic_reduced_element


@cache
def _cg(a: int, ma: int, b: int, mb: int, c: int, mc: int) -> float:
    return float(clebsch_gordan(*(Rational(x, 2) for x in (a, b, c, ma, mb, mc))))


def _spin(two_s: int) -> dict[int, np.ndarray]:
    s = two_s / 2
    projections = np.arange(-s, s + 1)
    plus = np.zeros((two_s + 1, two_s + 1))
    for col, m in enumerate(projections[:-1]):
        plus[col + 1, col] = sqrt(s * (s + 1) - m * (m + 1))
    return {-1: plus.T / sqrt(2), 0: np.diag(projections), 1: -plus / sqrt(2)}


@pytest.mark.parametrize("spins", [(1, 1), (2, 1), (2, 2), (2, 0)])
def test_nuclear_reduced_tensors_match_explicit_two_spin_matrices(spins: tuple[int, int]) -> None:
    nuclear = NuclearSpinSpec(spins)
    a, b = spins
    labels = [(total, m) for total in nuclear.two_I_values for m in range(-total, total + 1, 2)]
    transform = np.array([[_cg(a, ma, b, mb, total, m) for total, m in labels] for ma in range(-a, a + 1, 2) for mb in range(-b, b + 1, 2)])
    first = {q: np.kron(x, np.eye(b + 1)) for q, x in _spin(a).items()}
    second = {q: np.kron(np.eye(a + 1), x) for q, x in _spin(b).items()}
    for rank in (1, 2):
        tensors = []
        for site in (first, second):
            tensors.append(
                site
                if rank == 1
                else {
                    q: sum(
                        (_cg(2, 2 * p, 2, 2 * r, 4, 2 * q) * site[p] @ site[r] for p in (-1, 0, 1) for r in (-1, 0, 1)),
                        np.zeros_like(site[0]),
                    )
                    for q in range(-2, 3)
                }
            )
        if rank == 2:
            tensors.append(
                {
                    q: sum(
                        (_cg(2, 2 * p, 2, 2 * r, 4, 2 * q) * first[p] @ second[r] for p in (-1, 0, 1) for r in (-1, 0, 1)),
                        np.zeros_like(first[0]),
                    )
                    for q in range(-2, 3)
                }
            )
        for site, components in enumerate(tensors):
            for q, product_matrix in components.items():
                explicit = transform.T @ product_matrix @ transform
                reference = np.zeros_like(explicit)
                for row, (Ip, mp) in enumerate(labels):
                    for col, (total, m) in enumerate(labels):
                        reduced = (
                            nuclear_reduced_element(nuclear, Ip, total, nucleus=site + 1, rank=rank)
                            if site < 2
                            else nuclear_pair_reduced_element(nuclear, Ip, total)
                        )
                        angular = float(wigner_3j(*(Rational(x, 2) for x in (Ip, 2 * rank, total, -mp, 2 * q, m))))
                        reference[row, col] = (-1) ** ((Ip - mp) // 2) * angular * reduced
                np.testing.assert_allclose(reference, explicit, rtol=0, atol=2e-14)


@pytest.mark.parametrize(
    ("operator", "bra", "ket", "rank", "local"),
    [
        ("orbital", FSState(0, 5, 3, 2, 1, 1), FSState(0, 3, 3, 2, 1, 1), 1, 1.0),
        ("spin", FSState(0, 3, 1, 0, 1, 1), FSState(0, 1, -1, 0, 1, -1), 1, -1 / sqrt(2)),
        ("spin_dipole", FSState(0, 3, 1, 0, 1, 1), FSState(0, 1, -1, 0, 1, -1), 1, 1 / sqrt(2)),
        ("spin_dipole", FSState(0, 3, 1, 0, 1, 1), FSState(0, 1, 1, 0, 1, 1), 1, 1.0),
        ("spin_dipole_offdiag", FSState(0, 3, 1, 2, 1, -1), FSState(0, 1, -1, -2, 1, 1), 1, 1 / sqrt(2)),
        ("spin_dipole_offdiag", FSState(0, 3, -1, -2, 1, 1), FSState(0, 1, 1, 2, 1, -1), 1, -1 / sqrt(2)),
        ("axis", FSState(0, 6, 0, 0, 0, 0), FSState(0, 2, 0, 0, 0, 0), 2, 1.0),
        ("quadrupole_offdiag", FSState(0, 3, 3, 2, 1, 1), FSState(0, 3, -1, -2, 1, 1), 2, 1.0),
    ],
)
def test_rovibronic_reduced_tensors_match_direct_angle_integrals(operator: str, bra: FSState, ket: FSState, rank: int, local: float) -> None:
    x, weight = leggauss(48)
    theta = np.arccos(x)
    two_m = ket.two_j % 2
    two_mp = two_m + 2
    two_p = bra.two_omega - ket.two_omega
    left = norm_reduced_wigner_d_half(bra.two_j, two_mp, bra.two_omega, theta)
    right = norm_reduced_wigner_d_half(ket.two_j, two_m, ket.two_omega, theta)
    operator_d = norm_reduced_wigner_d_half(2 * rank, 2, two_p, theta) / sqrt((2 * rank + 1) / 2)
    explicit = float(np.sum(weight * left * operator_d * right) * local)
    angular = float(wigner_3j(*(Rational(x, 2) for x in (bra.two_j, 2 * rank, ket.two_j, -two_mp, 2, two_m))))
    analytic = (-1) ** ((bra.two_j - two_mp) // 2) * angular * rovibronic_reduced_element(bra, ket, operator)
    np.testing.assert_allclose(analytic, explicit, rtol=0, atol=2e-14)
