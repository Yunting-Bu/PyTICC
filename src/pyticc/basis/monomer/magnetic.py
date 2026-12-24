"""Static magnetic-field-dressed atom and diatom hyperfine monomer bases."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from math import isfinite
from numbers import Integral

import numpy as np
from loguru import logger
from numpy.typing import NDArray

from pyticc.basis.monomer.axial import Axial
from pyticc.constants import MagneticFieldUnit, magnetic_field_to_au
from pyticc.magnetic.operators import MagneticConstantsInput, PreparedMagneticOperator, prepare_magnetic_operator
from pyticc.quantum import doubled
from pyticc.spin.level import SpinLevelRef
from pyticc.spin.monomer import Monomer, _canonicalize_eigenvectors


def _readonly_array(values: object, dtype: np.dtype | type = np.float64) -> NDArray:
    array = np.array(values, dtype=dtype, copy=True)
    array.setflags(write=False)
    return array


@dataclass(frozen=True)
class MagneticBlock:
    r"""One fixed-(two_m, parity) magnetic-field-dressed monomer block.

    Formula:
        |alpha m epsilon> = sum_L d^{(m,epsilon)}_{L,alpha} |L m epsilon>,

        with field-free levels L referencing Monomer.blocks and the
        conserved parity epsilon. Blocks are diagonalized separately for every
        signed two_m (no mirror copying) within each vibrational sub-block.

    Members:
        two_m, parity: doubled signed projection and inversion eigenvalue
        levels: ordered field-free level references
        energies: absolute eigenvalues in Hartree, shape (n_state,)
        relative_energies: thresholds above the common reference in Hartree, shape (n_state,)
        coefficients: orthogonal matrix with rows for levels and columns for dressed states
    """

    two_m: int
    parity: int
    levels: tuple[SpinLevelRef, ...]
    energies: NDArray[np.float64]
    relative_energies: NDArray[np.float64]
    coefficients: NDArray[np.float64]

    def __post_init__(self) -> None:
        if isinstance(self.two_m, bool) or not isinstance(self.two_m, Integral):
            raise ValueError(f"two_m must be an integer, but got {self.two_m!r}")
        if isinstance(self.parity, bool) or self.parity not in (-1, 1):
            raise ValueError(f"parity must be -1 or +1, but got {self.parity!r}")
        energies = _readonly_array(self.energies)
        relative = _readonly_array(self.relative_energies)
        coefficients = _readonly_array(self.coefficients)
        n_levels = len(self.levels)
        if n_levels == 0:
            raise ValueError("MagneticBlock requires at least one level")
        if energies.shape != (n_levels,) or relative.shape != (n_levels,):
            raise ValueError("MagneticBlock energies must have shape (n_levels,)")
        if coefficients.shape != (n_levels, n_levels):
            raise ValueError("MagneticBlock coefficients must have shape (n_levels, n_levels)")
        if not np.all(np.isfinite(energies)) or not np.all(np.isfinite(relative)) or not np.all(np.isfinite(coefficients)):
            raise ValueError("MagneticBlock arrays must be finite")
        object.__setattr__(self, "two_m", int(self.two_m))
        object.__setattr__(self, "parity", int(self.parity))
        object.__setattr__(self, "energies", energies)
        object.__setattr__(self, "relative_energies", relative)
        object.__setattr__(self, "coefficients", coefficients)

    @property
    def m(self) -> float:
        """Return the signed projection on the field axis."""
        return self.two_m / 2

    @property
    def n_state(self) -> int:
        """Number of dressed eigenstates in this block."""
        return int(self.energies.size)


@dataclass(frozen=True)
class Magnetic:
    r"""Field-dressed atom or diatom hyperfine monomer eigenbasis.

    Members:
        monomer: Monomer - underlying field-free hyperfine basis
        magnetic_strength: float - axial magnetic field in atomic units
        blocks: tuple[MagneticBlock, ...] - fixed-(two_m, parity) blocks
        energy_zero: float - common absolute energy zero in atomic units
        is_identity_expansion: bool - whether all blocks expand identically in
            their field-free basis (only possible for an atomic monomer)
    """

    monomer: Monomer
    magnetic_strength: float
    blocks: tuple[MagneticBlock, ...]
    energy_zero: float
    is_identity_expansion: bool = False
    _block_map: dict[tuple[int, int], MagneticBlock] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.monomer, Monomer):
            raise TypeError("Magnetic requires a Monomer")
        if isinstance(self.magnetic_strength, bool) or not isfinite(float(self.magnetic_strength)):
            raise ValueError(f"magnetic_strength must be finite, but got {self.magnetic_strength!r}")
        if isinstance(self.energy_zero, bool) or not isfinite(float(self.energy_zero)):
            raise ValueError(f"energy_zero must be finite, but got {self.energy_zero!r}")
        mapping: dict[tuple[int, int], MagneticBlock] = {}
        for block in self.blocks:
            if not isinstance(block, MagneticBlock):
                raise TypeError("Magnetic blocks must contain MagneticBlock objects")
            key = (block.two_m, block.parity)
            if key in mapping:
                raise ValueError(f"Duplicate MagneticBlock key {key}")
            mapping[key] = block
        object.__setattr__(self, "magnetic_strength", float(self.magnetic_strength))
        object.__setattr__(self, "energy_zero", float(self.energy_zero))
        object.__setattr__(self, "_block_map", mapping)

    @property
    def two_m_parity_keys(self) -> tuple[tuple[int, int], ...]:
        """Available signed doubled projections and parities in block order."""
        return tuple((block.two_m, block.parity) for block in self.blocks)

    @property
    def is_atom(self) -> bool:
        """Whether this basis represents an atom."""
        return self.monomer.is_atom

    @property
    def is_diatom(self) -> bool:
        """Whether this basis represents a diatom."""
        return self.monomer.is_diatom

    @property
    def m_parity_keys(self) -> tuple[tuple[float, int], ...]:
        """Return all retained (m, parity) pairs."""
        return tuple((b.m, b.parity) for b in self.blocks)

    def block(self, m: float, parity: int) -> MagneticBlock:
        """Return one fixed-(m, parity) magnetic block."""
        if isinstance(parity, bool) or parity not in (-1, 1):
            raise ValueError(f"parity must be -1 or +1, but got {parity!r}")
        key = (doubled(m, "m", signed=True), int(parity))
        try:
            return self._block_map[key]
        except KeyError:
            raise KeyError(f"Unavailable (m, parity)={(m, parity)}. Available blocks: {self.m_parity_keys}") from None

    def relative_energies(self, m: float, parity: int) -> NDArray[np.float64]:
        """Return one block's dressed energies relative to energy_zero."""
        return self.block(m, parity).relative_energies


def available_magnetic_keys(monomer: Monomer) -> tuple[tuple[int, int], ...]:
    """Return all (two_m, parity) keys admitted by the field-free monomer blocks."""
    if not isinstance(monomer, Monomer):
        raise TypeError("available_magnetic_keys requires a Monomer")
    keys: set[tuple[int, int]] = set()
    for block in monomer.blocks:
        keys.update((two_m, block.parity) for two_m in range(-block.two_f, block.two_f + 1, 2))
    return tuple(sorted(keys, key=lambda item: (item[0], item[1])))


def _field_free_key(monomer: Monomer, level: SpinLevelRef) -> tuple[float, int, int]:
    block = monomer.blocks[level.block]
    energy = (block.reference_energy - monomer.energy_zero) + float(block.relative_energies[level.tau])
    return energy, level.block, level.tau


def _wigner_q0_matrix(two_fs: NDArray[np.int64], two_m: int) -> NDArray[np.float64]:
    """Vectorized closed-form (-1)^(f'-m) (f' 1 f; -m 0 m) for all pairs in two_fs."""
    n = two_fs.size
    out = np.zeros((n, n), dtype=np.float64)
    if n == 0:
        return out
    f_ket = np.broadcast_to(two_fs[None, :].astype(np.float64) * 0.5, (n, n))
    m = two_m * 0.5
    diff = two_fs[:, None] - two_fs[None, :]
    mask_eq = (diff == 0) & (two_fs[:, None] > 0)
    if np.any(mask_eq):
        f = f_ket[mask_eq]
        out[mask_eq] = m / np.sqrt(f * (f + 1.0) * (2.0 * f + 1.0))
    mask_up = diff == 2
    if np.any(mask_up):
        f = f_ket[mask_up]
        out[mask_up] = np.sqrt((f + 1.0 - m) * (f + 1.0 + m) / ((f + 1.0) * (2.0 * f + 1.0) * (2.0 * f + 3.0)))
    mask_dn = diff == -2
    if np.any(mask_dn):
        f = f_ket[mask_dn]
        out[mask_dn] = -np.sqrt((f - m) * (f + m) / (f * (2.0 * f - 1.0) * (2.0 * f + 1.0)))
    return out


def _prepared_subblock(
    monomer: Monomer,
    prepared: PreparedMagneticOperator,
    two_m: int,
    parity: int,
    block_indices: tuple[int, ...],
) -> tuple[tuple[SpinLevelRef, ...], NDArray[np.float64], float, NDArray[np.float64]]:
    cache_key = (two_m, parity, block_indices)
    cached = prepared._subblock_cache.get(cache_key)
    if cached is not None:
        return cached
    prepared_block = prepared.block(monomer.blocks[block_indices[0]].v, parity)
    allowed = set(block_indices)
    levels = tuple(level for level in prepared_block.levels if level.block in allowed)
    selected = np.asarray([prepared_block.index(level) for level in levels], dtype=np.intp)
    reduced = prepared_block.matrix[np.ix_(selected, selected)]
    two_fs = np.asarray([monomer.blocks[level.block].two_f for level in levels], dtype=np.int64)

    reference = min(float(monomer.blocks[index].reference_energy) for index in block_indices)
    offsets = np.asarray(
        [
            (monomer.blocks[level.block].reference_energy - reference) + float(monomer.blocks[level.block].relative_energies[level.tau])
            for level in levels
        ],
        dtype=np.float64,
    )
    zeeman_unit = -_wigner_q0_matrix(two_fs, two_m) * reduced
    scale = max(1.0, float(np.max(np.abs(zeeman_unit)))) if zeeman_unit.size else 1.0
    if not np.allclose(zeeman_unit, zeeman_unit.T, rtol=1e-12, atol=1e-14 * scale):
        raise ValueError("Magnetic monomer matrix is not Hermitian; check phase conventions")
    zeeman_unit = 0.5 * (zeeman_unit + zeeman_unit.T)
    zeeman_unit.setflags(write=False)
    offsets.setflags(write=False)
    entry = (levels, offsets, reference, zeeman_unit)
    prepared._subblock_cache[cache_key] = entry
    return entry


def _diagonalize_magnetic_subblock(
    monomer: Monomer,
    prepared: PreparedMagneticOperator,
    two_m: int,
    parity: int,
    block_indices: tuple[int, ...],
    strength: float,
) -> tuple[tuple[SpinLevelRef, ...], NDArray[np.float64], NDArray[np.float64], float]:
    levels, offsets, reference, zeeman_unit = _prepared_subblock(monomer, prepared, two_m, parity, block_indices)
    n_levels = len(levels)
    if strength == 0.0 or not np.any(zeeman_unit):
        order = np.argsort(offsets, kind="stable")
        eigenvalues = offsets[order]
        eigenvectors = np.zeros((n_levels, n_levels), dtype=np.float64)
        eigenvectors[order, np.arange(n_levels)] = 1.0
        return levels, eigenvalues, eigenvectors, reference
    hamiltonian = np.diag(offsets) + strength * zeeman_unit
    eigenvalues, eigenvectors = np.linalg.eigh(hamiltonian)
    eigenvectors = _canonicalize_eigenvectors(eigenvectors)
    return levels, eigenvalues, eigenvectors, reference


def build_magnetic(
    monomer: Monomer,
    constants_or_op: MagneticConstantsInput | PreparedMagneticOperator,
    *,
    magnetic_strength: float,
    axial: Axial | None = None,
    magnetic_strength_unit: MagneticFieldUnit = "au",
    two_m_values: Sequence[int] | None = None,
    energy_zero: float | None = None,
) -> Magnetic:
    r"""Build a magnetic-field-dressed Monomer for one atom or diatom.

    Formula:
        H_ab(B) = E_a delta_ab - B (-1)^(f_a-m) (f_a 1 f_b; -m 0 m) <a||mu||b>.
        Parentheses denote a Wigner 3-j symbol. The normalized field-free levels
        a, b have the same vibration, parity and signed projection m, |m| <= f_a,f_b.
        H is in Hartree, B is in atomic units and mu is the total magnetic moment.
        Columns d of the orthogonal eigenvector matrix satisfy H d = d diag(E_alpha).

    Inputs:
        monomer: Monomer - field-free hyperfine monomer
        constants_or_op: zeeman constants, CSV path, or PreparedMagneticOperator
        axial: additional fixed-(m, parity) interactions in Hartree, possibly coupling vibrational states
        magnetic_strength: signed axial magnetic field in magnetic_strength_unit
        magnetic_strength_unit: au, T, G, mT, or kG
        two_m_values: optional subset of signed doubled SF projections
        energy_zero: common absolute zero; defaults to monomer.energy_zero

    Returns:
        basis: Magnetic grouped by fixed (two_m, parity)
    """
    if not isinstance(monomer, Monomer):
        raise TypeError("build_magnetic requires a Monomer")
    strength = magnetic_field_to_au(magnetic_strength, magnetic_strength_unit)
    if isinstance(constants_or_op, PreparedMagneticOperator):
        if constants_or_op.monomer is not monomer:
            raise ValueError("PreparedMagneticOperator must belong to the same Monomer object")
        prepared = constants_or_op
    else:
        prepared = prepare_magnetic_operator(monomer, constants_or_op)

    available = available_magnetic_keys(monomer)
    if two_m_values is None:
        requested_keys = available
    else:
        if any(isinstance(value, bool) or not isinstance(value, Integral) for value in two_m_values):
            raise ValueError("two_m_values must contain integers")
        requested_m = tuple(sorted({int(value) for value in two_m_values}))
        available_m = {two_m for two_m, _ in available}
        unknown = tuple(value for value in requested_m if value not in available_m)
        if unknown:
            raise ValueError(f"two_m values {unknown} are unavailable; available values are {sorted(available_m)}")
        requested_set = set(requested_m)
        requested_keys = tuple(key for key in available if key[0] in requested_set)
    if not requested_keys:
        raise ValueError("No magnetic-field-dressed monomer blocks survived the projection selection")

    zero = float(monomer.energy_zero if energy_zero is None else energy_zero)
    if isinstance(energy_zero, bool) or not isfinite(zero):
        raise ValueError("energy_zero must be finite")

    blocks: list[MagneticBlock] = []
    for two_m, parity in requested_keys:
        eligible = []
        for block_index, spin_block in enumerate(monomer.blocks):
            if spin_block.parity != parity:
                continue
            if abs(two_m) > spin_block.two_f or (spin_block.two_f - two_m) % 2:
                continue
            eligible.append(block_index)
        if not eligible:
            continue
        by_v: dict[int | None, list[int]] = {}
        for block_index in eligible:
            by_v.setdefault(monomer.blocks[block_index].v, []).append(block_index)
        subblocks = []
        all_levels: list[SpinLevelRef] = []
        for v_key in sorted(by_v, key=lambda item: -1 if item is None else item):
            group = tuple(by_v[v_key])
            if axial is not None:
                all_levels.extend(_prepared_subblock(monomer, prepared, two_m, parity, group)[0])
                continue
            levels, eigenvalues, eigenvectors, reference = _diagonalize_magnetic_subblock(monomer, prepared, two_m, parity, group, strength)
            subblocks.append((levels, eigenvalues, eigenvectors, reference))
            all_levels.extend(levels)
        all_levels.sort(key=lambda level: _field_free_key(monomer, level))
        if axial is not None:
            # A custom reduced tensor may couple different vibrations.
            levels = tuple(all_levels)
            rows = {level: i for i, level in enumerate(levels)}
            reference = min(float(monomer.blocks[i].reference_energy) for i in eligible)
            matrix = axial.matrix(levels, two_m, strength)
            for indices in by_v.values():
                group_levels, offsets, ref, unit = _prepared_subblock(monomer, prepared, two_m, parity, tuple(indices))
                idx = [rows[level] for level in group_levels]
                matrix[np.ix_(idx, idx)] += np.diag(offsets + (ref - reference)) + strength * unit
            values, vectors = np.linalg.eigh(matrix)
            subblocks = [(levels, values, _canonicalize_eigenvectors(vectors), reference)]
        row_of = {level: index for index, level in enumerate(all_levels)}

        dressed: list[tuple[float, int, int, float, NDArray[np.float64], tuple[SpinLevelRef, ...]]] = []
        for sub_index, (levels, eigenvalues, eigenvectors, reference) in enumerate(subblocks):
            for col in range(eigenvalues.size):
                relative = (reference - zero) + float(eigenvalues[col])
                absolute = reference + float(eigenvalues[col])
                dressed.append((relative, sub_index, col, absolute, eigenvectors[:, col], levels))
        dressed.sort(key=lambda item: (item[0], item[1], item[2]))

        coefficients = np.zeros((len(all_levels), len(dressed)), dtype=np.float64)
        energies = np.empty(len(dressed), dtype=np.float64)
        relative_energies = np.empty(len(dressed), dtype=np.float64)
        for column, (relative, _, _, absolute, vector, levels) in enumerate(dressed):
            energies[column] = absolute
            relative_energies[column] = relative
            for row_level, value in zip(levels, vector, strict=True):
                coefficients[row_of[row_level], column] = value
        blocks.append(
            MagneticBlock(
                two_m=two_m,
                parity=parity,
                levels=tuple(all_levels),
                energies=energies,
                relative_energies=relative_energies,
                coefficients=coefficients,
            )
        )

    identity = bool(
        monomer.is_atom
        and all(
            block.coefficients.shape[0] == block.coefficients.shape[1]
            and np.array_equal(block.coefficients, np.eye(block.coefficients.shape[0], dtype=np.float64))
            for block in blocks
        )
    )
    logger.debug(
        "Prepared {} magnetic-dressed {} blocks ({} states) at B={:.6g} a.u.",
        len(blocks),
        monomer.kind,
        sum(block.n_state for block in blocks),
        strength,
    )
    return Magnetic(
        monomer=monomer,
        magnetic_strength=strength,
        blocks=tuple(blocks),
        energy_zero=zero,
        is_identity_expansion=identity,
    )
