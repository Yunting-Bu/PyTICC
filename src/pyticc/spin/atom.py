"""Atomic fine-structure bases, hyperfine constants, and electronic reduced tensors."""

from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
from math import isfinite, sqrt
from typing import TYPE_CHECKING, Literal

import numpy as np
from loguru import logger
from numpy.typing import NDArray

from pyticc.constants import EnergyUnit, energy_to_au
from pyticc.spin.nuclear import w6

if TYPE_CHECKING:
    from pyticc.tensor import TensorTerm

AtomicTensor = Literal["orbital", "spin", "quadrupole", "total_j"]


@dataclass(frozen=True)
class AtomFSBasis:
    """Experimental fine-structure monomer basis of one fixed-(L, S) atom.

    Members:
        two_L: int - twice orbital angular momentum L (nonnegative even)
        two_S: int - twice electronic spin S (nonnegative)
        atom_parity: int - intrinsic spatial parity epsilon = (-1)^(sum_a l_a)
        two_j_levels: tuple[int, ...] - retained twice-j fine-structure levels
        level_energies: NDArray[np.float64] - experimental level energies in Hartree
        energy_zero: float - threshold zero subtracted from level energies, Hartree
    """

    two_L: int
    two_S: int
    atom_parity: int
    two_j_levels: tuple[int, ...]
    level_energies: NDArray[np.float64]
    energy_zero: float

    @property
    def L(self) -> float:
        """Return the orbital angular momentum in units of hbar."""
        return self.two_L / 2

    @property
    def S(self) -> float:
        """Return the electronic spin in units of hbar."""
        return self.two_S / 2

    @property
    def j_levels(self) -> tuple[float, ...]:
        """Return the retained atomic angular momenta."""
        return tuple(j / 2 for j in self.two_j_levels)

    @property
    def thresholds(self) -> NDArray[np.float64]:
        """Return level energies relative to energy_zero in Hartree."""
        return self.level_energies - self.energy_zero


def build_atom_fs_basis(
    two_L: int,
    two_S: int,
    atom_parity: int,
    two_j_levels: Sequence[int],
    level_energies: float | Sequence[float],
    *,
    unit: EnergyUnit = "cm-1",
    energy_zero: float | None = None,
    fs_terms: Sequence["TensorTerm"] = (),
) -> AtomFSBasis:
    """Build the experimental fine-structure basis of one fixed-(L, S) atom."""
    if isinstance(two_L, bool) or not isinstance(two_L, int) or two_L < 0 or two_L % 2:
        message = f"two_L must be a nonnegative even integer (L is integral), but got {two_L}"
        logger.error(message)
        raise ValueError(message)
    if isinstance(two_S, bool) or not isinstance(two_S, int) or two_S < 0:
        message = f"two_S must be a nonnegative integer, but got {two_S}"
        logger.error(message)
        raise ValueError(message)
    if atom_parity not in (-1, 1):
        message = f"atom_parity must be -1 or 1, but got {atom_parity}"
        logger.error(message)
        raise ValueError(message)
    levels = tuple(two_j_levels)
    if not levels or any(isinstance(level, bool) or not isinstance(level, int) or level < 0 for level in levels):
        message = f"two_j_levels must contain nonnegative integers, but got {two_j_levels}"
        logger.error(message)
        raise ValueError(message)
    if len(set(levels)) != len(levels):
        message = f"two_j_levels must be unique for one term, but got {two_j_levels}"
        logger.error(message)
        raise ValueError(message)
    for level in levels:
        if (level - two_L) % 2 != two_S % 2 or not abs(two_L - two_S) <= level <= two_L + two_S:
            message = f"j={level / 2} is not a fine-structure level of L={two_L / 2}, S={two_S / 2}"
            logger.error(message)
            raise ValueError(message)
    values = np.asarray(level_energies, dtype=np.float64)
    if values.ndim == 0:
        energies_input = np.full(len(levels), float(values))
    elif values.ndim == 1 and values.size == len(levels):
        energies_input = values
    else:
        message = f"Expected {len(levels)} level energies, but got shape {np.shape(level_energies)}"
        logger.error(message)
        raise ValueError(message)
    if not np.all(np.isfinite(energies_input)):
        message = f"Level energies must be finite, but got {level_energies}"
        logger.error(message)
        raise ValueError(message)
    energies = np.asarray([energy_to_au(float(value), unit) for value in energies_input], dtype=np.float64)
    if fs_terms:
        from pyticc.tensor import atomic_block

        block = atomic_block(AtomFSBasis(two_L, two_S, atom_parity, levels, energies, 0.0))
        for term in fs_terms:
            correction = term.operator.matrix(block)
            if np.any(correction != np.diag(np.diag(correction))):
                raise ValueError("Atomic FS scalar must be diagonal in j")
            energies += term.value() * correction.diagonal()
    zero = float(np.min(energies)) if energy_zero is None else energy_to_au(float(energy_zero), unit)
    return AtomFSBasis(two_L, two_S, atom_parity, levels, energies, zero)


def structureless_atom_fs_basis(atom_parity: int = 1) -> AtomFSBasis:
    """Return a structureless (L=0, S=0, j=0, E=0) atomic fine-structure basis."""
    return build_atom_fs_basis(0, 0, atom_parity, (0,), (0.0,), unit="au", energy_zero=0.0)


@dataclass(frozen=True)
class AtomHFSConstants:
    r"""Hyperfine constants for a fixed-(L, S) atom, stored in Hartree.

    Formula:
        Supports both j-mixing tensor terms and standard per-j diagonal constants:
            h_hfs = orbital (L . I)
                  + fermi (S . I)
                  + quadrupole ([L x L]^2 . [I x I]^2)
                  + sum_j A_j P_j (j . I) P_j
                  + sum_j B_j P_j Q_j(j, I) P_j,
        where B_j uses the standard atomic electric-quadrupole convention:
            <j I f|Q_j|j I f> = [3 K(K+1)/2 - 2 I(I+1) j(j+1)] / [4 I(2I-1) j(2j-1)],
            K = f(f+1) - j(j+1) - I(I+1),
        which is expressed equivalently as a rank-2 scalar tensor product
        c_B(j,I) [j x j]^2 . [I x I]^2 inside each j block.

    Members:
        orbital: float - coefficient of L . I in Hartree (mixes j)
        fermi: float - coefficient of S . I in Hartree (mixes j)
        quadrupole: float - coefficient of [L x L]^2 . [I x I]^2 in Hartree (mixes j)
        A_j: tuple[float, ...] | None - optional per-j magnetic dipole A_j in Hartree,
            aligned with AtomFSBasis.two_j_levels
        B_j: tuple[float, ...] | None - optional per-j electric quadrupole B_j in Hartree,
            aligned with AtomFSBasis.two_j_levels
    """

    orbital: float = 0.0
    fermi: float = 0.0
    quadrupole: float = 0.0
    A_j: tuple[float, ...] | None = None
    B_j: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        for name in ("orbital", "fermi", "quadrupole"):
            val = float(getattr(self, name))
            if not isfinite(val):
                raise ValueError(f"AtomHFSConstants.{name} must be finite")
            object.__setattr__(self, name, val)
        for name in ("A_j", "B_j"):
            vals = getattr(self, name)
            if vals is not None:
                converted = tuple(float(x) for x in vals)
                if not all(isfinite(x) for x in converted):
                    raise ValueError(f"AtomHFSConstants.{name} must contain finite values")
                object.__setattr__(self, name, converted)

    @classmethod
    def from_unit(
        cls,
        unit: EnergyUnit,
        *,
        orbital: float = 0.0,
        fermi: float = 0.0,
        quadrupole: float = 0.0,
        A_j: Sequence[float] | None = None,
        B_j: Sequence[float] | None = None,
    ) -> "AtomHFSConstants":
        """Convert atomic hyperfine constants from the specified energy/frequency unit to Hartree."""
        factor = energy_to_au(1.0, unit)
        return cls(
            orbital=orbital * factor,
            fermi=fermi * factor,
            quadrupole=quadrupole * factor,
            A_j=None if A_j is None else tuple(float(x) * factor for x in A_j),
            B_j=None if B_j is None else tuple(float(x) * factor for x in B_j),
        )


@cache
def atomic_reduced_element(
    two_L: int,
    two_S: int,
    two_j_bra: int,
    two_j_ket: int,
    operator: AtomicTensor,
) -> float:
    r"""Return <L S j'||T^k||L S j> in the Condon--Shortley Wigner--Eckart convention.

    Formula:
        'orbital'    (k=1): (-1)^(L+S+j+1) sqrt[(2j'+1)(2j+1)] {L j' S; j L 1} <L||L||L>
        'spin'       (k=1): (-1)^(L+S+j'+1) sqrt[(2j'+1)(2j+1)] {S j' L; j S 1} <S||S||S>
        'quadrupole' (k=2): (-1)^(L+S+j+2) sqrt[(2j'+1)(2j+1)] {L j' S; j L 2} <L||[L x L]^2||L>
        'total_j'    (k=1): delta_{j'j} sqrt[j(j+1)(2j+1)]
    """
    if operator == "total_j":
        if two_j_bra != two_j_ket or two_j_ket == 0:
            return 0.0
        j = two_j_ket / 2.0
        return sqrt(j * (j + 1.0) * (two_j_ket + 1))

    prefactor = sqrt((two_j_bra + 1) * (two_j_ket + 1))
    if operator == "orbital":
        if two_L == 0:
            return 0.0
        L = two_L / 2.0
        phase = (-1.0) ** ((two_L + two_S + two_j_ket) // 2 + 1)
        return phase * prefactor * w6(two_L, two_j_bra, two_S, two_j_ket, two_L, 2) * sqrt(L * (L + 1.0) * (two_L + 1))
    if operator == "spin":
        if two_S == 0:
            return 0.0
        S = two_S / 2.0
        phase = (-1.0) ** ((two_L + two_S + two_j_bra) // 2 + 1)
        return phase * prefactor * w6(two_S, two_j_bra, two_L, two_j_ket, two_S, 2) * sqrt(S * (S + 1.0) * (two_S + 1))
    if operator == "quadrupole":
        if two_L < 2:
            return 0.0
        L = two_L / 2.0
        phase = (-1.0) ** ((two_L + two_S + two_j_ket) // 2 + 2)
        reduced_L2 = sqrt(L * (L + 1.0) * (two_L + 1) * (two_L - 1) * (two_L + 3) / 6.0)
        return phase * prefactor * w6(two_L, two_j_bra, two_S, two_j_ket, two_L, 4) * reduced_L2
    raise ValueError(f"Unknown atomic tensor operator {operator!r}")
