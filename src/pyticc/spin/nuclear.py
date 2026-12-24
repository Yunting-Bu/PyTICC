"""Nuclear-spin configurations, Wigner symbols, and total-I nuclear tensors."""

from dataclasses import dataclass
from functools import cache
from math import sqrt

from sympy import Rational
from sympy.physics.wigner import wigner_3j, wigner_6j, wigner_9j

from pyticc.quantum import doubled


@cache
def w3(*values: int) -> float:
    """Return one Wigner 3-j symbol for doubled integer arguments."""
    return float(wigner_3j(*(Rational(x, 2) for x in values)))


@cache
def w6(*values: int) -> float:
    """Return one Wigner 6-j symbol for doubled integer arguments."""
    try:
        return float(wigner_6j(*(Rational(x, 2) for x in values)))
    except ValueError:
        return 0.0


@cache
def w9(*values: int) -> float:
    """Return one Wigner 9-j symbol for doubled integer arguments."""
    try:
        return float(wigner_9j(*(Rational(x, 2) for x in values)))
    except ValueError:
        return 0.0


@dataclass(frozen=True)
class NuclearSpinSpec:
    r"""Fixed isotope nuclear spin configuration for an atom (1 site) or diatom (2 sites).

    Formula:
        For an atom with one nuclear spin s_1, the nuclear basis is |I m_I> with I = s_1.
        For a diatom with two nuclear spins (s_1, s_2), the coupled basis is
        |(s_1 s_2) I m_I> with I = |s_1 - s_2|, ..., s_1 + s_2.
        If exchange_parity is supplied (diatoms with identical nuclei only), retain
        states obeying

        epsilon (-1)^(s_1 + s_2 - I) = exchange_parity.

    Members:
        spins: tuple[float, ...] - isotope spins in units of hbar; length 1 for an atom,
            length 2 for a diatom
        exchange_parity: int | None - required parity-exchange product +/-1 for
            homonuclear diatoms; None applies no identical-nucleus selection
    """

    spins: tuple[float, ...]
    exchange_parity: int | None = None

    def __post_init__(self) -> None:
        if len(self.spins) not in (1, 2):
            raise ValueError("spins must contain 1 (atom) or 2 (diatom) isotope spins")
        object.__setattr__(self, "spins", tuple(doubled(s, "I") / 2 for s in self.spins))
        if isinstance(self.exchange_parity, bool) or self.exchange_parity not in (None, -1, 1):
            raise ValueError("exchange_parity must be None, -1, or +1")
        if self.exchange_parity is not None:
            if len(self.two_spins) != 2 or self.two_spins[0] != self.two_spins[1]:
                raise ValueError("Nuclear exchange selection requires a diatom with equal isotope spins")

    @property
    def two_spins(self) -> tuple[int, ...]:
        """Return doubled spins for Wigner algebra."""
        return tuple(int(s * 2) for s in self.spins)

    @property
    def I_values(self) -> tuple[float, ...]:
        """Return the allowed total nuclear spins."""
        return tuple(i / 2 for i in self.two_I_values)

    @property
    def n_sites(self) -> int:
        """Return the number of nuclear sites (1 for atom, 2 for diatom)."""
        return len(self.two_spins)

    @property
    def two_I_values(self) -> tuple[int, ...]:
        """Return the allowed total nuclear spins as twice-I integers."""
        if len(self.two_spins) == 1:
            return self.two_spins
        a, b = self.two_spins
        return tuple(range(abs(a - b), a + b + 1, 2))

    def allows(self, two_I: int, parity: int) -> bool:
        """Return whether a total-I, monomer-epsilon pair survives nuclear exchange."""
        if parity not in (-1, 1):
            raise ValueError("Monomer parity epsilon must be -1 or +1")
        if two_I not in self.two_I_values:
            return False
        if self.exchange_parity is None:
            return True
        exponent = (sum(self.two_spins) - two_I) // 2
        return parity * (-1) ** exponent == self.exchange_parity


def _single_spin_reduced(two_s: int, rank: int) -> float:
    """Return <s||I||s> (rank 1) or <s||[I x I]^2||s> (rank 2)."""
    s = two_s / 2.0
    if s == 0.0 or (rank == 2 and s < 1.0):
        return 0.0
    value = sqrt(s * (s + 1.0) * (two_s + 1))
    if rank == 2:
        value *= sqrt((two_s - 1) * (two_s + 3) / 6.0)
    return value


@cache
def nuclear_reduced_element(
    nuclear: NuclearSpinSpec,
    two_I_bra: int,
    two_I_ket: int,
    *,
    nucleus: int = 1,
    rank: int = 1,
) -> float:
    r"""Return a site nuclear tensor reduced in the total-I basis.

    Formula:
        Wigner--Eckart convention:
            <I' m'|N^k_p|I m> = (-1)^(I'-m') (I' k I; -m' p m) <I'||N^k||I>.

        Rank 1 is I_b; rank 2 is [I_b x I_b]^2.
        For a 1-site atom (I = s_1), <I'||N^k||I> = delta_{I'I} <s_1||N^k||s_1>.
        For a 2-site diatom,
            <I'||N_1^k||I> = (-1)^(s_1+s_2+I+k) sqrt[(2I'+1)(2I+1)]
                             {s_1 I' s_2; I s_1 k} <s_1||N^k||s_1>,
        and site 2 interchanges s_1, s_2 and replaces I by I' in the phase.
    """
    if rank not in (1, 2):
        raise ValueError("Nuclear tensor rank must be 1 or 2")
    if not 1 <= nucleus <= nuclear.n_sites:
        raise ValueError(f"nucleus must be in 1..{nuclear.n_sites}, but got {nucleus}")
    if two_I_bra not in nuclear.two_I_values or two_I_ket not in nuclear.two_I_values:
        return 0.0
    if nuclear.n_sites == 1:
        return _single_spin_reduced(nuclear.two_spins[0], rank) if two_I_bra == two_I_ket else 0.0
    first, second = nuclear.two_spins
    spin, other = (first, second) if nucleus == 1 else (second, first)
    single = _single_spin_reduced(spin, rank)
    if single == 0.0:
        return 0.0
    phase_I = two_I_ket if nucleus == 1 else two_I_bra
    phase = (-1.0) ** ((first + second + phase_I) // 2 + rank)
    return phase * sqrt((two_I_bra + 1) * (two_I_ket + 1)) * w6(spin, two_I_bra, other, two_I_ket, spin, 2 * rank) * single


@cache
def nuclear_pair_reduced_element(
    nuclear: NuclearSpinSpec,
    two_I_bra: int,
    two_I_ket: int,
    *,
    rank: int = 2,
) -> float:
    r"""Return the reduced tensor product [I_1 x I_2]^k in total-I space (diatoms only)."""
    if rank not in (0, 1, 2):
        raise ValueError("The product of two rank-one nuclear tensors has rank 0, 1, or 2")
    if nuclear.n_sites != 2:
        return 0.0
    if two_I_bra not in nuclear.two_I_values or two_I_ket not in nuclear.two_I_values:
        return 0.0
    a, b = nuclear.two_spins
    s1, s2 = a / 2.0, b / 2.0
    return (
        sqrt((two_I_bra + 1) * (two_I_ket + 1) * (2 * rank + 1))
        * w9(a, b, two_I_bra, a, b, two_I_ket, 2, 2, 2 * rank)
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
    r"""Return the 6-j angular factor for <j' I'; f|T^k . N^k|j I; f>.

    Formula:
        (-1)^(j + I' + f) {I' j' f; j I k}.
    """
    return (-1.0) ** ((two_j_ket + two_I_bra + two_f) // 2) * w6(two_I_bra, two_j_bra, two_f, two_j_ket, two_I_ket, 2 * rank)
