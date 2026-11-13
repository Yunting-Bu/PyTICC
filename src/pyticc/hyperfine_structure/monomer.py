"""Zero-field hyperfine monomers composed from existing fine-structure blocks."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from loguru import logger
from numpy.typing import NDArray

from pyticc.basis.podvr import VibPODVR
from pyticc.fine_structure.channel import FSMonomerBasis
from pyticc.hyperfine_structure.basis import (
    HFSCoupledState,
    HFSPrimitiveState,
    NuclearSpinSpec,
)
from pyticc.hyperfine_structure.constants import (
    HFSConstants,
    HFSConstantsTable,
    load_hfs_constants_csv,
)
from pyticc.hyperfine_structure.operators import effective_hyperfine_hamiltonian


@dataclass(frozen=True)
class HFSLevelBlock:
    r"""
    Hyperfine eigenlevels for a fixed (v,f,epsilon) monomer block.

    Formula:
        |v f tau epsilon> = sum_b coefficients_(b,tau) |b;f>,
        |b;f> = sum_a transform_(a,b) |a;f>,
        energies_tau = reference_energy + relative_energies_tau.

        b labels an FS eigenlevel coupled to I; a labels a signed FS
        primitive coupled to I. No m_f degeneracy is stored. relative_energies
        are obtained before adding the large reference back, retaining
        precision in small hyperfine shifts.

    Members:
        v: int - retained vibrational manifold
        two_f: int - twice conserved monomer angular momentum f
        parity: int - monomer epsilon, +/-1
        coupled_states: tuple[HFSCoupledState,...] - n coupled-FS rows
        primitive_states: tuple[HFSPrimitiveState,...] - n_primitive signed rows
        transform: NDArray[np.float64] - signed-to-coupled-FS embedding,
            shape (n_primitive,n)
        coefficients: NDArray[np.float64] - hyperfine eigenvectors,
            shape (n,n), columns ordered by tau
        energies: NDArray[np.float64] - absolute level energies, Hartree
        reference_energy: float - common numerical offset for this block
        relative_energies: NDArray[np.float64] - eigenvalues relative to that
            offset, Hartree; numerical offsets are not physical energy zeros
        hfs_matrix: NDArray[np.float64] - hyperfine contribution in coupled-FS
            rows, Hartree, shape (n,n)
    """

    v: int
    two_f: int
    parity: int
    coupled_states: tuple[HFSCoupledState, ...]
    primitive_states: tuple[HFSPrimitiveState, ...]
    transform: NDArray[np.float64]
    coefficients: NDArray[np.float64]
    energies: NDArray[np.float64]
    reference_energy: float
    relative_energies: NDArray[np.float64]
    hfs_matrix: NDArray[np.float64]

    @property
    def primitive_coefficients(self) -> NDArray[np.float64]:
        """Return signed primitive eigenvectors, rows primitive and columns tau."""
        return self.transform @ self.coefficients


@dataclass(frozen=True)
class HFSMonomerBasis:
    """
    Shared vibration, original fine structure, and hyperfine eigenlevels.

    Members:
        fine_structure: FSMonomerBasis - original monomer, kept by reference
        nuclear: NuclearSpinSpec - fixed isotope and exchange configuration
        blocks: tuple[HFSLevelBlock,...] - fixed-(v,f,epsilon) eigenblocks
        energy_zero: float - one physical energy zero for all blocks and I
            sectors, in Hartree; defaults to fine_structure.energy_zero
    """

    fine_structure: FSMonomerBasis
    nuclear: NuclearSpinSpec
    blocks: tuple[HFSLevelBlock, ...]
    energy_zero: float

    @property
    def vib(self) -> VibPODVR:
        """Return the unchanged shared vibrational PODVR basis."""
        return self.fine_structure.vib


def diagonalize_hfs_block(
    monomer: FSMonomerBasis,
    nuclear: NuclearSpinSpec,
    states: tuple[HFSCoupledState, ...],
    two_f: int,
    constants: HFSConstants,
) -> HFSLevelBlock:
    r"""
    Add hyperfine tensors and diagonalize one fixed-(v,f,epsilon) block.

    Formula:
        H_rel = diag(E_FS,b-E_ref) + H_hfs,
        H_rel C = C diag(e_rel), E_tau=E_ref+e_rel,tau,
        E_ref=min_b E_FS,b.

        The signed primitive transform is the existing monomer parity
        transform times its FS eigenvectors, embedded separately for each I.
        epsilon is therefore applied exactly once.

    Inputs:
        monomer: FSMonomerBasis - pre-existing FS energies and eigenvectors
        nuclear: NuclearSpinSpec - two fixed isotope spins
        states: tuple[HFSCoupledState,...] - nonempty coupled-FS basis
        two_f: int - twice the conserved monomer f
        constants: HFSConstants - energy coefficients in Hartree

    Returns:
        block: HFSLevelBlock - tau energies and both eigenvector representations
    """
    if not states:
        raise ValueError("Cannot diagonalize an empty hyperfine block")
    hfs = effective_hyperfine_hamiltonian(monomer, nuclear, states, two_f, constants)
    scale = float(np.max(np.abs(hfs)))
    if not np.allclose(hfs, hfs.T, rtol=1e-12, atol=1e-14 * scale):
        raise ValueError("Hyperfine tensor matrix is not Hermitian; check the tensor and phase conventions")
    original = np.array([monomer.blocks[s.block].energies[s.tau_fs] for s in states], dtype=np.float64)
    reference = float(np.min(original))
    relative, coefficients = np.linalg.eigh(np.diag(original - reference) + 0.5 * (hfs + hfs.T))
    for column in range(coefficients.shape[1]):
        pivot = int(np.argmax(np.abs(coefficients[:, column])))
        if coefficients[pivot, column] < 0:
            coefficients[:, column] *= -1
    primitives = tuple(
        sorted({HFSPrimitiveState(fs_state, state.two_I) for state in states for fs_state in monomer.blocks[state.block].primitive_states})
    )
    positions = {state: i for i, state in enumerate(primitives)}
    transform = np.zeros((len(primitives), len(states)), dtype=np.float64)
    for column, state in enumerate(states):
        block = monomer.blocks[state.block]
        fs_coefficients = block.transform @ block.coefficients[:, state.tau_fs]
        for fs_state, coefficient in zip(block.primitive_states, fs_coefficients, strict=True):
            transform[positions[HFSPrimitiveState(fs_state, state.two_I)], column] = coefficient
    first = monomer.blocks[states[0].block]
    return HFSLevelBlock(
        first.v,
        two_f,
        first.parity,
        states,
        primitives,
        transform,
        coefficients,
        reference + relative,
        reference,
        relative,
        hfs,
    )


def build_hfs_monomer_basis(
    fine_structure: FSMonomerBasis,
    nuclear: NuclearSpinSpec,
    constants: HFSConstants | HFSConstantsTable | Sequence[HFSConstants] | str | Path,
    *,
    two_f_values: Sequence[int] | None = None,
    energy_zero: float | None = None,
) -> HFSMonomerBasis:
    """
    Compose zero-field hyperfine blocks from an existing FS monomer.

    Inputs:
        fine_structure: FSMonomerBasis - shared vibration and FS blocks
        nuclear: NuclearSpinSpec - isotope spins and optional exchange rule
        constants: HFSConstants | HFSConstantsTable | Sequence | path -
            shared constants, one per v, or an explicit long-format CSV
        two_f_values: Sequence[int] | None - retained twice-f values; None
            keeps all j+I triangle-allowed values, including half integers
        energy_zero: float | None - one physical threshold zero, Hartree;
            None preserves the original FS zero across all nuclear sectors

    Returns:
        monomer: HFSMonomerBasis - energies and signed primitive eigenvectors;
            effective constants are v diagonal in this implementation
    """
    supplied = load_hfs_constants_csv(constants) if isinstance(constants, str | Path) else constants
    levels = sorted({block.v for block in fine_structure.blocks})
    if isinstance(supplied, HFSConstants):
        per_v = {v: supplied for v in levels}
    elif isinstance(supplied, HFSConstantsTable):
        per_v = {v: supplied.for_v(v) for v in levels}
    else:
        sequence = tuple(supplied)
        if len(sequence) != fine_structure.vib.energies.size:
            raise ValueError("Expected one hyperfine constants set per vibrational basis level")
        per_v = {v: sequence[v] for v in levels}
    retained = None if two_f_values is None else set(two_f_values)
    if retained is not None and any(isinstance(f, bool) or not isinstance(f, int) or f < 0 for f in retained):
        raise ValueError("two_f_values must contain nonnegative twice-f integers")
    groups: dict[tuple[int, int, int], list[HFSCoupledState]] = {}
    for block_index, block in enumerate(fine_structure.blocks):
        for two_I in nuclear.two_I_values:
            if not nuclear.allows(two_I, block.parity):
                continue
            for two_f in range(abs(block.two_j - two_I), block.two_j + two_I + 1, 2):
                if retained is not None and two_f not in retained:
                    continue
                group = groups.setdefault((block.v, two_f, block.parity), [])
                group.extend(HFSCoupledState(block_index, tau, two_I) for tau in range(len(block.energies)))
    if not groups:
        raise ValueError("No hyperfine states survive the f and nuclear-exchange selections")
    blocks = tuple(diagonalize_hfs_block(fine_structure, nuclear, tuple(states), two_f, per_v[v]) for (v, two_f, _), states in sorted(groups.items()))
    zero = fine_structure.energy_zero if energy_zero is None else float(energy_zero)
    if not np.isfinite(zero):
        raise ValueError("The shared hyperfine energy zero must be finite")
    logger.debug(
        "Prepared {} hyperfine monomer blocks with {} levels",
        len(blocks),
        sum(len(b.energies) for b in blocks),
    )
    return HFSMonomerBasis(fine_structure, nuclear, blocks, zero)
