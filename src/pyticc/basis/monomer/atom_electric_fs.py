"""Field-free atom fine-structure blocks for the mixed A+BC electric-field representation."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from math import isfinite
from numbers import Integral

import numpy as np
from loguru import logger
from numpy.typing import ArrayLike, NDArray

from pyticc.basis.monomer.diatom_electric_fs import FSElectricLevelRef, available_two_m_values
from pyticc.spin.monomer import SpinMonomerBasis


def _readonly_array(values: ArrayLike, dtype: np.dtype | type = np.float64) -> NDArray:
    array = np.array(values, dtype=dtype, copy=True)
    array.setflags(write=False)
    return array


@dataclass(frozen=True)
class AtomFSElectricBlock:
    r"""
    One fixed-two_m atom block in the mixed electric-field representation.

    Formula:
        The atom has no permanent-dipole Stark coupling within one fixed-parity
        LS term. Each state is the field-free atom level unchanged:

        |beta_X m_X> = |beta_X m_X>,    E_{beta_X m_X} = E_{beta_X}.

        Only levels with |m_X| <= j_X and matching projection parity are kept.
        The expansion in field-free atom levels is the identity.

    Members:
        two_m: int - twice the atom SF projection
        levels: tuple[FSElectricLevelRef, ...] - field-free SpinLevelBlock
            levels in ascending field-free energy order
        energies: NDArray[np.float64] - absolute atom energies, shape (D,)
        relative_energies: NDArray[np.float64] - energies minus atom energy zero,
            shape (D,)
        coefficients: NDArray[np.float64] - identity expansion, shape (D, D)
    """

    two_m: int
    levels: tuple[FSElectricLevelRef, ...]
    energies: NDArray[np.float64]
    relative_energies: NDArray[np.float64]

    @property
    def coefficients(self) -> NDArray[np.float64]:
        """Materialize the identity only for callers requesting dense coefficients."""
        identity = np.eye(len(self.levels))
        identity.setflags(write=False)
        return identity

    def __post_init__(self) -> None:
        if isinstance(self.two_m, bool) or not isinstance(self.two_m, Integral):
            raise ValueError(f"two_m must be an integer, but got {self.two_m!r}")
        energies = _readonly_array(self.energies)
        relative_energies = _readonly_array(self.relative_energies)
        n = len(self.levels)
        if energies.ndim != 1 or energies.size != n:
            raise ValueError(f"energies must have shape ({n},), but got {energies.shape}")
        if relative_energies.shape != (n,):
            raise ValueError(f"relative_energies must have shape ({n},), but got {relative_energies.shape}")
        object.__setattr__(self, "two_m", int(self.two_m))
        object.__setattr__(self, "energies", energies)
        object.__setattr__(self, "relative_energies", relative_energies)

    @property
    def n_state(self) -> int:
        """Return the number of atom levels in this block."""
        return int(self.energies.size)


@dataclass(frozen=True)
class AtomFSElectricBasis:
    r"""
    Atom fine-structure blocks grouped by fixed two_m, with no Stark mixing.

    The basis is field-independent: its levels, projections and identity
    expansion are shared by every electric-field strength.

    Members:
        monomer: SpinMonomerBasis - underlying field-free atomic basis
        blocks: tuple[AtomFSElectricBlock, ...] - blocks in ascending two_m order
        energy_zero: float - atom energy zero in atomic units
    """

    monomer: SpinMonomerBasis
    blocks: tuple[AtomFSElectricBlock, ...]
    energy_zero: float
    _block_map: dict[int, AtomFSElectricBlock] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.monomer, SpinMonomerBasis) or self.monomer.kind != "atom":
            raise TypeError("AtomFSElectricBasis requires an atomic SpinMonomerBasis")
        if self.monomer.nuclear is not None:
            raise ValueError("AtomFSElectricBasis currently requires nuclear spin to be omitted")
        if not isfinite(self.energy_zero):
            raise ValueError("energy_zero must be finite")
        block_map = {block.two_m: block for block in self.blocks}
        if len(block_map) != len(self.blocks):
            raise ValueError("AtomFSElectricBasis blocks must have unique two_m values")
        object.__setattr__(self, "_block_map", block_map)

    @property
    def is_identity_expansion(self) -> bool:
        """Return True because fixed-parity atomic states have no Stark mixing."""
        return True

    @property
    def two_m_values(self) -> tuple[int, ...]:
        """Return the available doubled projections in ascending order."""
        return tuple(block.two_m for block in self.blocks)

    def block(self, two_m: int) -> AtomFSElectricBlock:
        """Get one fixed-two_m atom block."""
        if isinstance(two_m, bool) or not isinstance(two_m, Integral):
            raise ValueError(f"two_m must be an integer, but got {two_m!r}")
        key = int(two_m)
        try:
            return self._block_map[key]
        except KeyError:
            message = f"two_m={key} is unavailable; available blocks are {self.two_m_values}"
            logger.error(message)
            raise KeyError(message) from None

    def relative_energies(self, two_m: int) -> NDArray[np.float64]:
        """Get one block's atom energies relative to energy_zero."""
        return self.block(two_m).relative_energies


def available_atom_two_m_values(monomer: SpinMonomerBasis) -> tuple[int, ...]:
    """Return every doubled projection admitted by the field-free atom levels."""
    if not isinstance(monomer, SpinMonomerBasis) or monomer.kind != "atom":
        raise TypeError("available_atom_two_m_values requires an atomic SpinMonomerBasis")
    return available_two_m_values(monomer)


def build_AtomFSElectricBasis(
    monomer: SpinMonomerBasis,
    *,
    two_m_values: Sequence[int] | None = None,
    energy_zero: float | None = None,
) -> AtomFSElectricBasis:
    r"""
    Build fixed-two_m atom blocks with identity field-free expansion.

    The electric field does not couple states inside one fixed-parity atomic
    LS term, so no atom diagonalization is performed. The returned blocks are
    independent of the field strength.

    Inputs:
        monomer: SpinMonomerBasis - field-free atomic fine-structure basis
            without nuclear spin
        two_m_values: Sequence[int] | None - doubled projections to build;
            None builds every projection admitted by the field-free levels
        energy_zero: float | None - atom energy zero; None keeps monomer.energy_zero

    Returns:
        basis: AtomFSElectricBasis - atom blocks grouped by two_m
    """
    if not isinstance(monomer, SpinMonomerBasis) or monomer.kind != "atom":
        raise TypeError("build_AtomFSElectricBasis requires an atomic SpinMonomerBasis")
    if monomer.nuclear is not None:
        raise ValueError("AtomFSElectricBasis currently requires nuclear spin to be omitted")
    available = available_atom_two_m_values(monomer)
    if two_m_values is None:
        requested = available
    else:
        if any(isinstance(value, bool) or not isinstance(value, Integral) for value in two_m_values):
            raise ValueError("two_m_values must contain integers")
        requested = tuple(sorted({int(value) for value in two_m_values}))
    unknown = tuple(value for value in requested if value not in available)
    if unknown:
        raise ValueError(f"two_m values {unknown} are unavailable; available values are {available}")
    if not requested:
        raise ValueError("No atom field-free projections survived the selection")
    zero = float(monomer.energy_zero if energy_zero is None else energy_zero)
    if not isfinite(zero):
        raise ValueError("energy_zero must be finite")
    common_reference = min(float(block.reference_energy) for block in monomer.blocks)
    zero_relative = zero - common_reference

    blocks: list[AtomFSElectricBlock] = []
    for two_m in requested:
        selected: list[tuple[float, FSElectricLevelRef]] = []
        for block_idx, block in enumerate(monomer.blocks):
            if abs(two_m) > block.two_f or (block.two_f - two_m) % 2:
                continue
            offset = float(block.reference_energy - common_reference)
            for tau, relative in enumerate(block.relative_energies):
                selected.append((offset + float(relative), FSElectricLevelRef(block_idx, tau)))
        if not selected:
            continue
        selected.sort(key=lambda entry: (entry[0], entry[1].block, entry[1].tau))
        levels = tuple(entry[1] for entry in selected)
        level_energies = np.asarray([entry[0] for entry in selected], dtype=np.float64)
        atom_energies = common_reference + level_energies
        blocks.append(
            AtomFSElectricBlock(
                two_m=two_m,
                levels=levels,
                energies=atom_energies,
                relative_energies=level_energies - zero_relative,
            )
        )
    if not blocks:
        raise ValueError("No atom blocks survived the projection selection")
    return AtomFSElectricBasis(monomer=monomer, blocks=tuple(blocks), energy_zero=zero)
