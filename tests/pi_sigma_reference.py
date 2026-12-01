"""Independent SF B/F matrix formula from Q. Ma's Hibridon basis 20.

Reference: hibridon/hibridon, lib/bases/hiba20_2pi1sg.F90, v2pi1sg.
https://github.com/hibridon/hibridon/blob/master/lib/bases/hiba20_2pi1sg.F90
Only angular-momentum identities are evaluated here; no production
quadrature, rotor functions, or PES angular evaluator is used.
"""

from functools import cache

import numpy as np
from sympy import Rational
from sympy.physics.wigner import wigner_3j, wigner_6j, wigner_9j

from pyticc.basis.angle import clebsch_gordan_half
from pyticc.spin import SpinChannelBasis


@cache
def _symbol(kind: int, values: tuple[int, ...]) -> float:
    try:
        return float({3: wigner_3j, 6: wigner_6j, 9: wigner_9j}[kind](*(Rational(value, 2) for value in values)))
    except ValueError:
        return 0.0


def sf_term_matrix(basis: SpinChannelBasis, orbital_orders: np.ndarray, l_X: int, l_Y: int, ell: int, diagonal: bool) -> np.ndarray:
    r"""Evaluate the independent SF coefficient matrix multiplying one B/F term.

    Formula:
        M = phase sqrt[(2j_X'+1)(2j_Y'+1)(2j12'+1)(2l'+1)
                      (2j_X+1)(2j_Y+1)(2j12+1)(2l+1)(2L+1)]
          (j_Y' L_Y j_Y;0 0 0) (l' L l;0 0 0)
          {j12 l J;l' j12' L} {j_X j_Y j12;j_X' j_Y' j12';L_X L_Y L}
          times O, where
        O_B=c12'c12 (j_X' L_X j_X;-1/2 0 1/2)
            -c32'c32 (j_X' L_X j_X;-3/2 0 3/2),
        O_F=epsilon_h [c12'c32 (j_X' L_X j_X;-1/2 2 -3/2)
            -c32'c12 (j_X' L_X j_X;-3/2 2 -1/2)],
        phase=(-1)^(J+L_X-L_Y+j_X-j_Y+j12'-l-l'-1/2).
        Retain epsilon_h' epsilon_h (-1)^(j_X'+j_X+L_X)=-1.
        The Hibridon e/f index is epsilon_h=epsilon_X (-1)^(j_X-1/2).
        c12,c32 are sqrt(2) times the signed Lambda=+1 primitive amplitudes
        for Omega=1/2,3/2. All coupled states are normalized, with angular
        momenta in hbar units; all row/bra labels carry primes.
        The matrix is independent of R and dimensionless. Its diagonal
        channel phases may differ from PyTICC's highest-K-positive SF choice.

    Inputs:
        basis: FSDiatomDiatomBasis - 2Pi X plus spin-zero Sigma Y channels
        orbital_orders: array - integer SF l for each ladder column
        l_X,l_Y,ell: int - potential angular ranks L_X,L_Y,L
        diagonal: bool - B term if True, F term otherwise

    Returns:
        matrix: array - independent real SF matrix in basis internal/ell order
    """
    labels = []
    for channel, orbital in zip(basis, orbital_orders, strict=True):
        bx, by = basis.monomer_X.blocks[channel.block_X], basis.monomer_Y.blocks[channel.block_Y]
        primitive = bx.primitive_coefficients[:, channel.tau_X]
        c12 = sum(
            np.sqrt(2) * coefficient
            for state, coefficient in zip(bx.primitive_states, primitive, strict=True)
            if state.fs_state.two_lambda == 2 and state.fs_state.two_omega == 1
        )
        c32 = sum(
            np.sqrt(2) * coefficient
            for state, coefficient in zip(bx.primitive_states, primitive, strict=True)
            if state.fs_state.two_lambda == 2 and state.fs_state.two_omega == 3
        )
        labels.append((bx.two_f, bx.parity * (-1) ** ((bx.two_f - 1) // 2), c12, c32, by.two_f, channel.two_fXY, 2 * int(orbital)))
    result = np.zeros((len(basis), len(basis)))
    for row, bra in enumerate(labels):
        jp, ep, ap, bp, kp, j12p, lp = bra
        for column, ket in enumerate(labels):
            j, e, a, b, k, j12, ll = ket
            if ep * e * (-1) ** ((jp + j) // 2 + l_X) == 1:
                continue
            three = _symbol(3, (kp, 2 * l_Y, k, 0, 0, 0)) * _symbol(3, (lp, 2 * ell, ll, 0, 0, 0))
            if three == 0:
                continue
            if diagonal:
                three *= ap * a * _symbol(3, (jp, 2 * l_X, j, -1, 0, 1)) - bp * b * _symbol(3, (jp, 2 * l_X, j, -3, 0, 3))
            else:
                three *= e * (ap * b * _symbol(3, (jp, 2 * l_X, j, -1, 4, -3)) - bp * a * _symbol(3, (jp, 2 * l_X, j, -3, 4, -1)))
            six = _symbol(6, (j12, ll, basis.two_J, lp, j12p, 2 * ell))
            nine = _symbol(9, (j, k, j12, jp, kp, j12p, 2 * l_X, 2 * l_Y, 2 * ell))
            phase = (-1) ** ((basis.two_J + 2 * l_X - 2 * l_Y + j - k + j12p - ll - lp - 1) // 2)
            prefactor = np.sqrt(np.prod(np.asarray([jp + 1, kp + 1, j12p + 1, lp + 1, j + 1, k + 1, j12 + 1, ll + 1, 2 * ell + 1], dtype=float)))
            result[row, column] = phase * prefactor * three * six * nine
    return result


@cache
def _triple_d(jp: int, mp: int, op: int, rank: int, projection: int, body_projection: int, j: int, m: int, omega: int) -> float:
    r"""Integrate two normalized rotor functions and a raw spherical rotation.

    Formula:
        Integral d(cos theta) dtilde^(j')_(m',Omega') d^L_(M,kappa)
          dtilde^j_(m,Omega)=sqrt[(2j'+1)(2j+1)] (-1)^(m'-Omega')
          (j' L j;-m' M m)(j' L j;-Omega' kappa Omega),
        when m'=m+M and Omega'=Omega+kappa. Other projections vanish after
        the full cyclic-angle integrals. dtilde=sqrt[(2j+1)/2]d.

    Inputs:
        jp,mp,op,j,m,omega: int - doubled bra/ket j,m,Omega in hbar units
        rank,projection,body_projection: int - doubled L,M,kappa of the raw d

    Returns:
        value: float - real dimensionless rotor integral
    """
    if mp != m + projection or op != omega + body_projection:
        return 0.0
    return (
        np.sqrt((jp + 1) * (j + 1))
        * (-1) ** ((mp - op) // 2)
        * _symbol(3, (jp, rank, j, -mp, projection, m))
        * _symbol(3, (jp, rank, j, -op, body_projection, omega))
    )


def bf_term_matrix(basis: SpinChannelBasis, l_X: int, l_Y: int, ell: int, diagonal: bool) -> np.ndarray:
    r"""Integrate one B/F term analytically using independent triple-D 3j identities.

    Formula:
        Integral d(cos theta) dtilde^(j')_(m',Omega')
          d^L_(M,kappa) dtilde^j_(m,Omega)
          =sqrt[(2j'+1)(2j+1)] (-1)^(m'-Omega')
           (j' L j;-m' M m) (j' L j;-Omega' kappa Omega),
        when m'=m+M and Omega'=Omega+kappa. The full torsional integral
        imposes these projection equalities. Couple each rotor pair with
        independent CGs and multiply the potential CG <L_X M,L_Y -M|L0>.
        For F, kappa=+2 has coefficient one; kappa=-2 has coefficient
        (-1)^(L_X+L_Y-L), since W_(-,+)=conj(W_(+,-)). This includes odd-sum
        F terms, verified here independently of the legacy even-sum comparison.

    Inputs:
        basis: FSDiatomDiatomBasis - normalized 2Pi+1Sigma BF channels
        l_X,l_Y,ell: int - potential angular ranks L_X,L_Y,L
        diagonal: bool - B if True, F otherwise

    Returns:
        matrix: array - dimensionless real analytic BF matrix in channel order
    """
    result = np.zeros((len(basis), len(basis)))
    for row, bra in enumerate(basis):
        bx, by = basis.monomer_X.blocks[bra.block_X], basis.monomer_Y.blocks[bra.block_Y]
        xb, yb = bx.primitive_coefficients[:, bra.tau_X], by.primitive_coefficients[:, bra.tau_Y]
        for column, ket in enumerate(basis):
            if bra.two_K != ket.two_K:
                continue
            kx, ky = basis.monomer_X.blocks[ket.block_X], basis.monomer_Y.blocks[ket.block_Y]
            xk, yk = kx.primitive_coefficients[:, ket.tau_X], ky.primitive_coefficients[:, ket.tau_Y]
            for pax, cxb in zip(bx.primitive_states, xb, strict=True):
                ax = pax.fs_state
                for pcx, cxk in zip(kx.primitive_states, xk, strict=True):
                    cx = pcx.fs_state
                    delta = ax.two_lambda - cx.two_lambda
                    if ax.two_sigma != cx.two_sigma or (diagonal and delta != 0) or (not diagonal and abs(delta) != 4):
                        continue
                    phase = (-1) ** (l_X + l_Y - ell) if delta == -4 else 1
                    for pay, cyb in zip(by.primitive_states, yb, strict=True):
                        ay = pay.fs_state
                        for pcy, cyk in zip(ky.primitive_states, yk, strict=True):
                            cy = pcy.fs_state
                            value = 0.0
                            for mx in range(-cx.two_j, cx.two_j + 1, 2):
                                my = ket.two_K - mx
                                if abs(my) > cy.two_j:
                                    continue
                                cg_ket = clebsch_gordan_half(cx.two_j, mx, cy.two_j, my, ket.two_fXY)
                                for M in range(-min(l_X, l_Y), min(l_X, l_Y) + 1):
                                    mxp, myp = mx + 2 * M, my - 2 * M
                                    if abs(mxp) > ax.two_j or abs(myp) > ay.two_j:
                                        continue
                                    cg_bra = clebsch_gordan_half(ax.two_j, mxp, ay.two_j, myp, bra.two_fXY)
                                    cg_potential = clebsch_gordan_half(2 * l_X, 2 * M, 2 * l_Y, -2 * M, 2 * ell)
                                    polar_X = _triple_d(ax.two_j, mxp, ax.two_omega, 2 * l_X, 2 * M, delta, cx.two_j, mx, cx.two_omega)
                                    polar_Y = _triple_d(ay.two_j, myp, ay.two_omega, 2 * l_Y, -2 * M, 0, cy.two_j, my, cy.two_omega)
                                    value += cg_bra * cg_ket * cg_potential * polar_X * polar_Y
                            result[row, column] += phase * cxb * cxk * cyb * cyk * value
    return result
