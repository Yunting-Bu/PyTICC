"""Unified fine-structure and hyperfine-structure monomer eigenbases (atoms and diatoms)."""

from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
from math import sqrt
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np
from loguru import logger
from numpy.typing import NDArray

from pyticc.basis.podvr import VibPODVR
from pyticc.basis.rovib import RovibBasis
from pyticc.constants import EnergyUnit
from pyticc.spin.atom import (
    AtomFSBasis,
    AtomHFSConstants,
    atomic_reduced_element,
    build_atom_fs_basis,
)
from pyticc.spin.diatom import (
    SITE_CONSTANT_NAMES,
    DiatomFSBasis,
    FSState,
    HFSConstants,
    HFSConstantsTable,
    RovibronicTensor,
    load_hfs_constants_csv,
    rovibronic_reduced_element,
)
from pyticc.spin.nuclear import (
    NuclearSpinSpec,
    nuclear_pair_reduced_element,
    nuclear_reduced_element,
    scalar_coupling_element,
)

if TYPE_CHECKING:
    from pyticc.tensor import TensorTerm

MonomerKind = Literal["atom", "diatom"]


@dataclass(frozen=True, order=True)
class SpinCoupledState:
    """One fine-structure eigenlevel coupled to total nuclear spin I.

    For a diatom, fs_block indexes DiatomFSBasis.blocks and tau_fs indexes the
    eigenlevel in that block. For an atom, fs_block indexes AtomFSBasis.two_j_levels
    and tau_fs is 0. When nuclear spin is omitted, two_I is 0 and f = j.
    """

    fs_block: int
    tau_fs: int
    two_I: int

    @property
    def I(self) -> float:  # noqa: E743
        """Return the total nuclear spin."""
        return self.two_I / 2


@dataclass(frozen=True, order=True)
class DiatomPrimitiveState:
    """Signed diatomic Hund-case-(a) primitive coupled to total nuclear spin I."""

    fs_state: FSState
    two_I: int


@dataclass(frozen=True)
class SpinLevelBlock:
    """Unified monomer eigenlevels for one fixed (v, f, epsilon) block.

    Formula:
        |zeta f kappa_f epsilon> = sum_{zeta^FS, j, I} U_{zeta^FS j I, zeta}
                                   |zeta^FS j I; f kappa_f epsilon>.

        energies = reference_energy + relative_energies, preserving precision
        in small hyperfine splittings relative to large vibrational/FS offsets.
    """

    v: int | None
    two_f: int
    parity: int
    coupled_states: tuple[SpinCoupledState, ...]
    coefficients: NDArray[np.float64]
    energies: NDArray[np.float64]
    reference_energy: float
    relative_energies: NDArray[np.float64]
    hfs_matrix: NDArray[np.float64]
    primitive_states: tuple[DiatomPrimitiveState, ...] = ()
    primitive_transform: NDArray[np.float64] | None = None

    @property
    def f(self) -> float:
        """Return the total monomer angular momentum including nuclear spin."""
        return self.two_f / 2

    @property
    def primitive_coefficients(self) -> NDArray[np.float64]:
        """Return signed diatomic primitive eigenvectors (n_primitive, n_tau)."""
        if self.primitive_transform is None:
            raise ValueError("primitive_coefficients is only defined for diatomic monomer blocks")
        return self.primitive_transform @ self.coefficients


@dataclass(frozen=True)
class Monomer:
    """Unified eigenbasis for an atom or diatom, with or without nuclear spin.

    Members:
        kind: 'atom' | 'diatom'
        fs: AtomFSBasis | DiatomFSBasis - underlying fine-structure eigenbasis
        nuclear: NuclearSpinSpec | None - None omits nuclear spin (I=0, f=j)
        blocks: tuple[SpinLevelBlock, ...] - fixed-(v, f, epsilon) eigenblocks
        energy_zero: float - shared physical threshold zero in Hartree
    """

    kind: MonomerKind
    fs: AtomFSBasis | DiatomFSBasis
    nuclear: NuclearSpinSpec | None
    blocks: tuple[SpinLevelBlock, ...]
    energy_zero: float

    @property
    def is_atom(self) -> bool:
        return self.kind == "atom"

    @property
    def is_diatom(self) -> bool:
        return self.kind == "diatom"

    @property
    def has_nuclear_spin(self) -> bool:
        return self.nuclear is not None

    @property
    def S(self) -> float:
        """Return the electronic spin."""
        return self.two_S / 2

    @property
    def two_S(self) -> int:
        return self.fs.two_S

    @property
    def two_L(self) -> int:
        if not isinstance(self.fs, AtomFSBasis):
            raise TypeError("two_L is only defined for atomic monomers")
        return self.fs.two_L

    @property
    def two_lambda_abs(self) -> int:
        if not isinstance(self.fs, DiatomFSBasis):
            raise TypeError("two_lambda_abs is only defined for diatomic monomers")
        return self.fs.two_lambda_abs

    @property
    def vib(self) -> VibPODVR:
        if not isinstance(self.fs, DiatomFSBasis):
            raise TypeError("vib is only defined for diatomic monomers")
        return self.fs.vib

    @property
    def rovib(self) -> RovibBasis:
        """Return numerical radial functions with axes (grid, v, j)."""
        if not isinstance(self.fs, DiatomFSBasis) or self.fs.rovib is None:
            raise TypeError("Numerical rovibrational functions require a diatom prepared without constants")
        return self.fs.rovib

    @property
    def Eint(self) -> NDArray[np.float64]:
        """Return the numerical singlet thresholds [v, j] in hartree, infinity for omitted states."""
        if self.has_nuclear_spin:
            raise TypeError("Use the f-resolved level blocks for nuclear spin")
        energies = np.full_like(self.rovib.E_vj, np.inf)
        for block in self.blocks:
            energies[block.v, block.two_f // 2] = block.energies[0] - self.energy_zero
        return energies

    @property
    def orbital_projections(self) -> tuple[int, ...]:
        """Return signed orbital projections in units of hbar."""
        return tuple(q // 2 for q in self.two_orbital_projections)

    @property
    def two_orbital_projections(self) -> tuple[int, ...]:
        """Return all signed doubled orbital projections a_i for this monomer."""
        if isinstance(self.fs, AtomFSBasis):
            return tuple(range(-self.fs.two_L, self.fs.two_L + 1, 2))
        return (0,) if self.fs.two_lambda_abs == 0 else (-self.fs.two_lambda_abs, self.fs.two_lambda_abs)

    def fs_j(self, state: SpinCoupledState) -> float:
        """Return the angular momentum of the fine-structure component."""
        return self.fs_two_j(state) / 2

    def fs_two_j(self, state: SpinCoupledState) -> int:
        """Return twice the fine-structure angular momentum j of a coupled state."""
        if isinstance(self.fs, AtomFSBasis):
            return self.fs.two_j_levels[state.fs_block]
        return self.fs.blocks[state.fs_block].two_j


def _canonicalize_eigenvectors(coefficients: NDArray[np.float64]) -> NDArray[np.float64]:
    for col in range(coefficients.shape[1]):
        pivot = int(np.argmax(np.abs(coefficients[:, col])))
        if coefficients[pivot, col] < 0:
            coefficients[:, col] *= -1
    return coefficients


def _atom_hfs_matrix(
    fs: AtomFSBasis,
    nuclear: NuclearSpinSpec,
    states: tuple[SpinCoupledState, ...],
    two_f: int,
    constants: AtomHFSConstants,
) -> NDArray[np.float64]:
    """Construct the atomic hyperfine matrix in the coupled |j I; f> basis (Paper §2.3)."""
    n = len(states)
    matrix = np.zeros((n, n), dtype=np.float64)
    if constants.A_j is not None and len(constants.A_j) != len(fs.two_j_levels):
        raise ValueError("AtomHFSConstants.A_j length must match AtomFSBasis.two_j_levels")
    if constants.B_j is not None and len(constants.B_j) != len(fs.two_j_levels):
        raise ValueError("AtomHFSConstants.B_j length must match AtomFSBasis.two_j_levels")

    two_I = nuclear.two_spins[0]
    I_val = two_I / 2.0
    f_val = two_f / 2.0
    n1 = nuclear_reduced_element(nuclear, two_I, two_I, nucleus=1, rank=1)
    n2 = nuclear_reduced_element(nuclear, two_I, two_I, nucleus=1, rank=2)

    for row, bra in enumerate(states):
        jp = fs.two_j_levels[bra.fs_block]
        for col, ket in enumerate(states):
            j = fs.two_j_levels[ket.fs_block]
            ang1 = scalar_coupling_element(jp, bra.two_I, j, ket.two_I, two_f, 1)
            ang2 = scalar_coupling_element(jp, bra.two_I, j, ket.two_I, two_f, 2)
            if constants.orbital:
                matrix[row, col] += constants.orbital * ang1 * atomic_reduced_element(fs.two_L, fs.two_S, jp, j, "orbital") * n1
            if constants.fermi:
                matrix[row, col] += constants.fermi * ang1 * atomic_reduced_element(fs.two_L, fs.two_S, jp, j, "spin") * n1
            if constants.quadrupole:
                matrix[row, col] += constants.quadrupole * ang2 * atomic_reduced_element(fs.two_L, fs.two_S, jp, j, "quadrupole") * n2
            if row == col:
                if constants.A_j is not None and constants.A_j[bra.fs_block]:
                    matrix[row, col] += constants.A_j[bra.fs_block] * ang1 * atomic_reduced_element(fs.two_L, fs.two_S, jp, j, "total_j") * n1
                if constants.B_j is not None and constants.B_j[bra.fs_block]:
                    j_val = j / 2.0
                    if j_val >= 1.0 and I_val >= 1.0:
                        K = f_val * (f_val + 1.0) - j_val * (j_val + 1.0) - I_val * (I_val + 1.0)
                        denom = 4.0 * I_val * (2.0 * I_val - 1.0) * j_val * (2.0 * j_val - 1.0)
                        matrix[row, col] += (
                            constants.B_j[bra.fs_block] * (1.5 * K * (K + 1.0) - 2.0 * I_val * (I_val + 1.0) * j_val * (j_val + 1.0)) / denom
                        )
    return matrix


def _diatom_hfs_matrix(
    fs: DiatomFSBasis,
    nuclear: NuclearSpinSpec,
    states: tuple[SpinCoupledState, ...],
    two_f: int,
    constants: HFSConstants,
) -> NDArray[np.float64]:
    """Construct the diatomic hyperfine matrix in the coupled |v j tau_FS I; f epsilon> basis (Paper §2.3)."""
    if nuclear.exchange_parity is not None:
        for name in SITE_CONSTANT_NAMES:
            if getattr(constants, name)[0] != getattr(constants, name)[1]:
                raise ValueError(f"Identical-nucleus exchange selection requires equal {name} site constants")

    @cache
    def reduced(bra: SpinCoupledState, ket: SpinCoupledState, operator: RovibronicTensor) -> float:
        left, right = fs.blocks[bra.fs_block], fs.blocks[ket.fs_block]
        c_left = left.transform @ left.coefficients[:, bra.tau_fs]
        c_right = right.transform @ right.coefficients[:, ket.tau_fs]
        return sum(
            a * b * rovibronic_reduced_element(row_s, col_s, operator)
            for row_s, a in zip(left.primitive_states, c_left, strict=True)
            for col_s, b in zip(right.primitive_states, c_right, strict=True)
            if a != 0.0 and b != 0.0
        )

    terms: tuple[tuple[str, RovibronicTensor, int], ...] = (
        ("orbital", "orbital", 1),
        ("fermi", "spin", 1),
        ("spin_dipole", "spin_dipole", 1),
        ("spin_dipole_offdiag", "spin_dipole_offdiag", 1),
        ("spin_rotation", "rotation", 1),
        ("quadrupole", "axis", 2),
        ("quadrupole_offdiag", "quadrupole_offdiag", 2),
    )
    matrix = np.zeros((len(states), len(states)), dtype=np.float64)
    for row, bra in enumerate(states):
        jp = fs.blocks[bra.fs_block].two_j
        for col, ket in enumerate(states):
            j = fs.blocks[ket.fs_block].two_j
            angular = {k: scalar_coupling_element(jp, bra.two_I, j, ket.two_I, two_f, k) for k in (1, 2)}
            for name, operator, rank in terms:
                for site, constant in enumerate(getattr(constants, name), 1):
                    if constant:
                        matrix[row, col] += (
                            constant
                            * angular[rank]
                            * reduced(bra, ket, operator)
                            * nuclear_reduced_element(nuclear, bra.two_I, ket.two_I, nucleus=site, rank=rank)
                        )
            if constants.spin_spin_dipole:
                matrix[row, col] -= (
                    sqrt(6)
                    * constants.spin_spin_dipole
                    * angular[2]
                    * reduced(bra, ket, "axis")
                    * nuclear_pair_reduced_element(nuclear, bra.two_I, ket.two_I)
                )
            if constants.spin_spin_scalar and bra == ket:
                I_val, s1, s2 = bra.two_I / 2.0, nuclear.two_spins[0] / 2.0, nuclear.two_spins[1] / 2.0
                matrix[row, col] += constants.spin_spin_scalar * (I_val * (I_val + 1) - s1 * (s1 + 1) - s2 * (s2 + 1)) / 2
    return matrix


def _build_diatom_primitive_transform(
    fs: DiatomFSBasis,
    states: tuple[SpinCoupledState, ...],
) -> tuple[tuple[DiatomPrimitiveState, ...], NDArray[np.float64]]:
    primitives = tuple(
        sorted({DiatomPrimitiveState(fs_state, state.two_I) for state in states for fs_state in fs.blocks[state.fs_block].primitive_states})
    )
    positions = {state: i for i, state in enumerate(primitives)}
    transform = np.zeros((len(primitives), len(states)), dtype=np.float64)
    for col, state in enumerate(states):
        block = fs.blocks[state.fs_block]
        fs_coeff = block.transform @ block.coefficients[:, state.tau_fs]
        for fs_state, coeff in zip(block.primitive_states, fs_coeff, strict=True):
            transform[positions[DiatomPrimitiveState(fs_state, state.two_I)], col] = coeff
    return primitives, transform


def _diagonalize_spin_block(
    fs: AtomFSBasis | DiatomFSBasis,
    v: int | None,
    two_f: int,
    parity: int,
    states: tuple[SpinCoupledState, ...],
    original_energies: NDArray[np.float64],
    hfs_matrix: NDArray[np.float64],
) -> SpinLevelBlock:
    scale = float(np.max(np.abs(hfs_matrix))) if hfs_matrix.size else 0.0
    if scale > 0.0 and not np.allclose(hfs_matrix, hfs_matrix.T, rtol=1e-12, atol=1e-14 * scale):
        raise ValueError("Hyperfine tensor matrix is not Hermitian; check the tensor and phase conventions")
    reference = float(np.min(original_energies))
    if scale == 0.0:
        order = np.argsort(original_energies, kind="stable")
        states = tuple(states[i] for i in order)
        original_energies = original_energies[order]
        relative = original_energies - reference
        coefficients = np.eye(len(states), dtype=np.float64)
        hfs_ordered = np.zeros((len(states), len(states)), dtype=np.float64)
    else:
        relative, coefficients = np.linalg.eigh(np.diag(original_energies - reference) + 0.5 * (hfs_matrix + hfs_matrix.T))
        coefficients = _canonicalize_eigenvectors(coefficients)
        hfs_ordered = hfs_matrix
    if isinstance(fs, DiatomFSBasis):
        primitives, transform = _build_diatom_primitive_transform(fs, states)
    else:
        primitives, transform = (), None
    return SpinLevelBlock(
        v=v,
        two_f=two_f,
        parity=parity,
        coupled_states=states,
        coefficients=coefficients,
        energies=reference + relative,
        reference_energy=reference,
        relative_energies=relative,
        hfs_matrix=hfs_ordered,
        primitive_states=primitives,
        primitive_transform=transform,
    )


def build_spin_monomer(
    fs: AtomFSBasis | DiatomFSBasis,
    *,
    nuclear: NuclearSpinSpec | None = None,
    hfs_constants: AtomHFSConstants | HFSConstants | HFSConstantsTable | Sequence[HFSConstants] | str | Path | None = None,
    hfs_terms: Sequence["TensorTerm"] = (),
    two_f_values: Sequence[int] | None = None,
    energy_zero: float | None = None,
) -> Monomer:
    """Build a unified Monomer from an AtomFSBasis or DiatomFSBasis.

    When nuclear is None, nuclear spin is omitted (I=0, f=j, pure fine structure).
    When nuclear is supplied and hfs_constants is None, nuclear spin is retained
    with h_hfs = 0 (no monomer hyperfine splitting, nuclear transitions still enabled).
    """
    if not isinstance(fs, AtomFSBasis | DiatomFSBasis):
        raise TypeError("fs must be an AtomFSBasis or DiatomFSBasis")
    kind: MonomerKind = "atom" if isinstance(fs, AtomFSBasis) else "diatom"
    if nuclear is None and hfs_constants is not None:
        raise ValueError("hfs_constants cannot be supplied when nuclear is None")
    if nuclear is not None:
        expected_sites = 1 if kind == "atom" else 2
        if nuclear.n_sites != expected_sites:
            raise ValueError(f"{kind} monomer requires a {expected_sites}-site NuclearSpinSpec, got {nuclear.n_sites}")

    if hfs_terms:
        if nuclear is None:
            raise ValueError("hfs_terms require nuclear spin")
        if nuclear.exchange_parity is not None:
            raise ValueError("Custom HFS operators do not yet support nuclear exchange selection")
        if any(term.operator.basis != f"{kind}_hfs" for term in hfs_terms):
            raise ValueError(f"hfs_terms require {kind}_hfs operators")

    def add_terms(matrix: NDArray[np.float64], states: tuple[SpinCoupledState, ...], two_f: int) -> None:
        if hfs_terms:
            from pyticc.tensor import hyperfine_block

            assert nuclear is not None
            block = hyperfine_block(fs, nuclear, states, two_f)
            for term in hfs_terms:
                matrix += term.value(v=fs.blocks[states[0].fs_block].v if isinstance(fs, DiatomFSBasis) else None) * term.operator.matrix(block)

    retained_f = None if two_f_values is None else set(two_f_values)
    if retained_f is not None and any(isinstance(f, bool) or not isinstance(f, int) or f < 0 for f in retained_f):
        raise ValueError("two_f_values must contain nonnegative twice-f integers")

    if isinstance(fs, AtomFSBasis):
        if hfs_constants is not None and not isinstance(hfs_constants, AtomHFSConstants):
            raise TypeError("Atomic monomer requires AtomHFSConstants")
        two_I_list = (0,) if nuclear is None else nuclear.two_I_values
        groups: dict[int, list[SpinCoupledState]] = {}
        for level_idx, two_j in enumerate(fs.two_j_levels):
            for two_I in two_I_list:
                for two_f in range(abs(two_j - two_I), two_j + two_I + 1, 2):
                    if retained_f is not None and two_f not in retained_f:
                        continue
                    groups.setdefault(two_f, []).append(SpinCoupledState(level_idx, 0, two_I))
        if not groups:
            raise ValueError("No atomic spin states survive the f selection")
        blocks: list[SpinLevelBlock] = []
        for two_f, state_list in sorted(groups.items()):
            states = tuple(state_list)
            energies = np.array([fs.level_energies[s.fs_block] for s in states], dtype=np.float64)
            hfs = (
                np.zeros((len(states), len(states)), dtype=np.float64)
                if nuclear is None or hfs_constants is None
                else _atom_hfs_matrix(fs, nuclear, states, two_f, hfs_constants)
            )
            add_terms(hfs, states, two_f)
            blocks.append(_diagonalize_spin_block(fs, None, two_f, fs.atom_parity, states, energies, hfs))
    else:
        per_v: dict[int, HFSConstants] | None = None
        if hfs_constants is not None:
            supplied = load_hfs_constants_csv(hfs_constants) if isinstance(hfs_constants, str | Path) else hfs_constants
            levels = sorted({block.v for block in fs.blocks})
            if isinstance(supplied, HFSConstants):
                per_v = {v: supplied for v in levels}
            elif isinstance(supplied, HFSConstantsTable):
                per_v = {v: supplied.for_v(v) for v in levels}
            elif isinstance(supplied, Sequence):
                seq = tuple(supplied)
                if len(seq) != fs.vib.energies.size:
                    raise ValueError("Expected one hyperfine constants set per vibrational basis level")
                per_v = {v: seq[v] for v in levels}
            else:
                raise TypeError("Diatomic monomer requires HFSConstants, HFSConstantsTable, sequence, or CSV path")
        groups_d: dict[tuple[int, int, int], list[SpinCoupledState]] = {}
        for block_idx, fs_block in enumerate(fs.blocks):
            two_I_list = (0,) if nuclear is None else tuple(i for i in nuclear.two_I_values if nuclear.allows(i, fs_block.parity))
            for two_I in two_I_list:
                for two_f in range(abs(fs_block.two_j - two_I), fs_block.two_j + two_I + 1, 2):
                    if retained_f is not None and two_f not in retained_f:
                        continue
                    group = groups_d.setdefault((fs_block.v, two_f, fs_block.parity), [])
                    group.extend(SpinCoupledState(block_idx, tau, two_I) for tau in range(len(fs_block.energies)))
        if not groups_d:
            raise ValueError("No diatomic spin states survive the f and nuclear-exchange selections")
        blocks = []
        for (v, two_f, parity), state_list in sorted(groups_d.items()):
            states = tuple(state_list)
            energies = np.array([fs.blocks[s.fs_block].energies[s.tau_fs] for s in states], dtype=np.float64)
            hfs = (
                np.zeros((len(states), len(states)), dtype=np.float64)
                if nuclear is None or per_v is None
                else _diatom_hfs_matrix(fs, nuclear, states, two_f, per_v[v])
            )
            add_terms(hfs, states, two_f)
            if fs.rovib is not None and np.any(hfs):
                waves = np.column_stack([fs.radial_two_j(v, fs.blocks[s.fs_block].two_j) for s in states])
                hfs *= waves.T @ waves
            blocks.append(_diagonalize_spin_block(fs, v, two_f, parity, states, energies, hfs))

    zero = fs.energy_zero if energy_zero is None else float(energy_zero)
    if not np.isfinite(zero):
        raise ValueError("Monomer energy_zero must be finite")
    logger.debug("Prepared {} {} spin monomer blocks ({} levels)", len(blocks), kind, sum(len(b.energies) for b in blocks))
    return Monomer(kind, fs, nuclear, tuple(blocks), zero)


def prepare_atom(
    two_L: int | None = None,
    two_S: int | None = None,
    atom_parity: int = 1,
    two_j_levels: Sequence[int] | None = None,
    level_energies: float | Sequence[float] | None = None,
    *,
    unit: EnergyUnit = "cm-1",
    nuclear: NuclearSpinSpec | None = None,
    hfs_constants: AtomHFSConstants | None = None,
    fs_terms: Sequence["TensorTerm"] = (),
    hfs_terms: Sequence["TensorTerm"] = (),
    two_f_values: Sequence[int] | None = None,
    energy_zero: float | None = None,
) -> Monomer:
    """Prepare an atomic monomer for ordinary, spin-resolved or electric-field scattering.

    Inputs:
        two_L, two_S: doubled electronic orbital and spin angular momenta
        atom_parity: intrinsic parity (+1 or -1)
        two_j_levels, level_energies: retained doubled j values and energies in unit
            (a scalar assigns the same energy to every j). Omit all four level
            arguments for a single L=S=j=0 state at zero energy.
        unit, energy_zero: energy unit and reference (default: lowest corrected FS energy)
        nuclear, hfs_constants: one-site nuclear spin and optional hyperfine couplings
        fs_terms, hfs_terms: additional atomic tensor operators
        two_f_values: retained doubled f values (default: all allowed)

    Returns:
        Atomic Monomer. build_system adapts a structureless atom
        to ordinary rovibrational channels automatically.
    """
    if two_L is None and two_S is None and two_j_levels is None and level_energies is None:
        two_L, two_S, two_j_levels, level_energies = 0, 0, (0,), 0.0
    elif two_L is None or two_S is None or two_j_levels is None or level_energies is None:
        raise ValueError("Supply two_L, two_S, two_j_levels and level_energies together, or omit all four")

    fs = build_atom_fs_basis(two_L, two_S, atom_parity, two_j_levels, level_energies, unit=unit, energy_zero=energy_zero, fs_terms=fs_terms)
    return build_spin_monomer(
        fs, nuclear=nuclear, hfs_constants=hfs_constants, hfs_terms=hfs_terms, two_f_values=two_f_values, energy_zero=fs.energy_zero
    )


# Backward-compatible name for existing spin-resolved scripts.
prepare_atom_monomer = prepare_atom


def prepare_structureless_atom(atom_parity: int = 1) -> Monomer:
    """Return a structureless (L=0, S=0, I=0, j=0, E=0) Monomer."""
    return prepare_atom(atom_parity=atom_parity)
