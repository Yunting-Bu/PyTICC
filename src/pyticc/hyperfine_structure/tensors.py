"""Analytic total-I nuclear tensors and scalar angular recoupling."""

from functools import cache
from math import sqrt

from sympy import Rational
from sympy.physics.wigner import wigner_3j, wigner_6j, wigner_9j

from pyticc.hyperfine_structure.basis import NuclearSpinSpec


@cache
def _w3(*values: int) -> float:
    return float(wigner_3j(*(Rational(x, 2) for x in values)))


@cache
def _w6(*values: int) -> float:
    try:
        return float(wigner_6j(*(Rational(x, 2) for x in values)))
    except ValueError:
        return 0.0


@cache
def _w9(*values: int) -> float:
    try:
        return float(wigner_9j(*(Rational(x, 2) for x in values)))
    except ValueError:
        return 0.0


@cache
def nuclear_reduced_element(
    nuclear: NuclearSpinSpec,
    two_I_bra: int,
    two_I_ket: int,
    *,
    nucleus: int,
    rank: int = 1,
) -> float:
    r"""
    Return a site nuclear tensor reduced in the coupled total-I basis.

    Formula:
        The Wigner--Eckart convention is

        <I' m'|T^k_q|I m>
          = (-1)^(I'-m') (I' k I; -m' q m) <I'||T^k||I>.

        Rank one is I_a; rank two is [I_a x I_a]^2. For site one,

        <I'||T_1^k||I> =
          (-1)^(s_1+s_2+I+k) sqrt[(2I'+1)(2I+1)]
          {s_1 I' s_2; I s_1 k} <s_1||T^k||s_1>.

        Site two interchanges s_1,s_2 and replaces I by I' in the phase.
        The single-spin reduced elements are sqrt[s(s+1)(2s+1)] and
        sqrt[s(s+1)(2s+1)(2s-1)(2s+3)/6] for ranks one and two.

    Inputs:
        nuclear: NuclearSpinSpec - fixed isotope spins
        two_I_bra, two_I_ket: int - twice bra/ket total nuclear spins
        nucleus: int - physical site 1 or 2
        rank: int - tensor rank 1 or 2

    Returns:
        reduced: float - dimensionless real reduced matrix element
    """
    if nucleus not in (1, 2) or rank not in (1, 2):
        raise ValueError("nucleus must be 1 or 2 and nuclear tensor rank must be 1 or 2")
    if two_I_bra not in nuclear.two_I_values or two_I_ket not in nuclear.two_I_values:
        return 0.0
    first, second = nuclear.two_spins
    spin, other = (first, second) if nucleus == 1 else (second, first)
    s = spin / 2.0
    if s == 0.0 or (rank == 2 and s < 1.0):
        return 0.0
    single = sqrt(s * (s + 1.0) * (spin + 1))
    if rank == 2:
        single *= sqrt((spin - 1) * (spin + 3) / 6.0)
    phase_I = two_I_ket if nucleus == 1 else two_I_bra
    phase = (-1.0) ** ((first + second + phase_I) // 2 + rank)
    return phase * sqrt((two_I_bra + 1) * (two_I_ket + 1)) * _w6(spin, two_I_bra, other, two_I_ket, spin, 2 * rank) * single


@cache
def nuclear_pair_reduced_element(nuclear: NuclearSpinSpec, two_I_bra: int, two_I_ket: int, *, rank: int = 2) -> float:
    r"""
    Return the reduced tensor product [I_1 x I_2]^k in total-I space.

    Formula:
        <I'||[I_1 x I_2]^k||I>
          = sqrt[(2I'+1)(2I+1)(2k+1)]
            {s_1 s_2 I'; s_1 s_2 I; 1 1 k}
            sqrt[s_1(s_1+1)(2s_1+1)s_2(s_2+1)(2s_2+1)].

        The braces are a Wigner 9-j symbol, and the Wigner--Eckart convention
        is that of nuclear_reduced_element. For two spin-half nuclei and
        k=2 the only nonzero reduced element is <1||T^2||1>=sqrt(5)/2.

    Inputs:
        nuclear: NuclearSpinSpec - fixed two isotope spins
        two_I_bra, two_I_ket: int - twice bra/ket total nuclear spins
        rank: int - coupled product rank 0, 1, or 2

    Returns:
        reduced: float - dimensionless real reduced matrix element
    """
    if rank not in (0, 1, 2):
        raise ValueError("The product of two rank-one nuclear tensors has rank 0, 1, or 2")
    if two_I_bra not in nuclear.two_I_values or two_I_ket not in nuclear.two_I_values:
        return 0.0
    a, b = nuclear.two_spins
    s1, s2 = a / 2.0, b / 2.0
    return (
        sqrt((two_I_bra + 1) * (two_I_ket + 1) * (2 * rank + 1))
        * _w9(a, b, two_I_bra, a, b, two_I_ket, 2, 2, 2 * rank)
        * sqrt(s1 * (s1 + 1) * (a + 1) * s2 * (s2 + 1) * (b + 1))
    )


def scalar_coupling_element(
    two_j_bra: int,
    two_I_bra: int,
    two_j_ket: int,
    two_I_ket: int,
    two_f: int,
    rank: int,
) -> float:
    r"""
    Return the angular factor for a rovibronic--nuclear scalar product.

    Formula:
        <(j'I')f m|A^k dot T^k|(jI)f m>
          = (-1)^(j+I'+f) {I' j' f; j I k}
            <j'||A^k||j><I'||T^k||I>.

        This function returns the phase and 6-j factor, independent of m.

    Inputs:
        two_j_bra, two_I_bra: int - twice bra angular momenta
        two_j_ket, two_I_ket: int - twice ket angular momenta
        two_f: int - twice conserved monomer total angular momentum f
        rank: int - common tensor rank

    Returns:
        factor: float - dimensionless scalar recoupling factor
    """
    return (-1.0) ** ((two_j_ket + two_I_bra + two_f) // 2) * _w6(two_I_bra, two_j_bra, two_f, two_j_ket, two_I_ket, 2 * rank)
