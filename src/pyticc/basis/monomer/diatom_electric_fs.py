"""Permanent-dipole axial electric-field-dressed diatomic fine-structure monomer basis."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from math import isfinite, sqrt
from numbers import Integral
from pathlib import Path

import numpy as np
from loguru import logger
from numpy.typing import ArrayLike, NDArray

from pyticc.basis.dvr import phase_fix
from pyticc.electric import ElectricResponseTable, ElectronicElectricResponseTable, load_response_csv
from pyticc.spin.monomer import SpinMonomerBasis
from pyticc.spin.nuclear import w3


# ----------------------------------------------------------------------------------------
def _readonly_array(values: ArrayLike, dtype: np.dtype | type = np.float64) -> NDArray:
    array = np.array(values, dtype=dtype, copy=True)
    array.setflags(write=False)
    return array


# ----------------------------------------------------------------------------------------
@dataclass(frozen=True, order=True)
class FSElectricLevelRef:
    """Reference to one field-free fine-structure eigenlevel.

    Members:
        block: int - index into SpinMonomerBasis.blocks
        tau: int - eigenlevel index inside that block
    """

    block: int
    tau: int


# ----------------------------------------------------------------------------------------
@dataclass(frozen=True)
class DiatomFSElectricBlock:
    r"""
    One fixed-two_m electric-field-dressed fine-structure block.

    Formula:
        Only the axial permanent-dipole interaction is included:

        H_d = -E_field * mu_z(r) * D^{1*}_{00}(omega)
            = -E_field * mu_z(r) * cos(theta_SF).

        In the fixed-m subspace of field-free fine-structure eigenlevels
        L = (block, tau) with |m| <= j_L,

        [h^(m)]_{L'L} = E_L delta_{L'L}
                         + (-1)^(j_{L'}-m) (j_{L'} 1 j_L; -m 0 m)
                           <L'||T^(1)||L>,

        where the m-independent reduced permanent-dipole element is

        <L'||T^(1)||L>
          = -E_field * <v'|mu_z(r)|v> * sqrt[(2 j_{L'}+1)(2 j_L+1)]
            * sum_{xi} c_{xi}^{L'} c_{xi}^{L} (-1)^(j_{L'}-Omega)
              (j_{L'} 1 j_L; -Omega 0 Omega),

        non-zero only between opposite field-free monomer parities.
        Diagonalization gives

        |alpha two_m> = sum_L d_{L alpha}^{(m)} |L two_m>,

        with alpha in ascending dressed-energy order. For two_m < 0, the
        eigenvectors follow the exact xz-mirror relation

        d_{L alpha}^{(-m)} = epsilon_L (-1)^(j_L - |m|) d_{L alpha}^{(+|m|)}.

    Members:
        two_m: int - twice the conserved SF projection
        levels: tuple[FSElectricLevelRef, ...] - field-free levels in
            ascending field-free energy order
        energies: NDArray[np.float64] - absolute dressed energies, shape (D,)
        relative_energies: NDArray[np.float64] - energies minus the monomer
            energy zero, shape (D,)
        coefficients: NDArray[np.float64] - expansion d_{L alpha}, shape
            (n_levels, D)
    """

    two_m: int
    levels: tuple[FSElectricLevelRef, ...]
    energies: NDArray[np.float64]
    relative_energies: NDArray[np.float64]
    coefficients: NDArray[np.float64]

    def __post_init__(self) -> None:
        object.__setattr__(self, "energies", _readonly_array(self.energies))
        object.__setattr__(self, "relative_energies", _readonly_array(self.relative_energies))
        object.__setattr__(self, "coefficients", _readonly_array(self.coefficients))

    @property
    def n_state(self) -> int:
        """Return the number of dressed states in this block."""
        return int(self.energies.size)


# ----------------------------------------------------------------------------------------
@dataclass(frozen=True)
class DiatomFSElectricBasis:
    r"""
    Electric-field-dressed diatomic fine-structure eigenstates grouped by two_m.

    Members:
        monomer: SpinMonomerBasis - underlying field-free fine-structure basis
        blocks: tuple[DiatomFSElectricBlock, ...] - dressed blocks in ascending
            two_m order
        energy_zero: float - common absolute energy zero, in atomic units
        electric_strength: float - electric-field strength in atomic units
        response_table: ElectricResponseTable | ElectronicElectricResponseTable |
            None - response data; only the common mu_z(r) enters the
            first-version Stark Hamiltonian
        dipole_integrals: NDArray[np.float64] - vibrational matrix elements
            <v'|-E_field mu_z(r)|v>, shape (n_v, n_v)
    """

    monomer: SpinMonomerBasis
    blocks: tuple[DiatomFSElectricBlock, ...]
    energy_zero: float
    electric_strength: float
    response_table: ElectricResponseTable | ElectronicElectricResponseTable | None
    dipole_integrals: NDArray[np.float64]
    _block_map: dict[int, DiatomFSElectricBlock] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not self.monomer.is_diatom:
            raise TypeError("DiatomFSElectricBasis requires a diatomic SpinMonomerBasis")
        if not isfinite(self.energy_zero):
            raise ValueError("energy_zero must be finite")
        if not isfinite(self.electric_strength):
            raise ValueError("electric_strength must be finite")
        object.__setattr__(self, "dipole_integrals", _readonly_array(self.dipole_integrals))
        object.__setattr__(self, "_block_map", {block.two_m: block for block in self.blocks})

    @property
    def two_m_values(self) -> tuple[int, ...]:
        """Return the available doubled SF projections in ascending order."""
        return tuple(block.two_m for block in self.blocks)

    @property
    def two_j_max(self) -> int:
        """Return the largest doubled field-free angular momentum j."""
        return max(block.two_f for block in self.monomer.blocks)

    def block(self, two_m: int) -> DiatomFSElectricBlock:
        """Get one fixed-two_m dressed block."""
        if isinstance(two_m, bool) or not isinstance(two_m, Integral):
            message = f"two_m must be an integer, but got {two_m!r}"
            logger.error(message)
            raise ValueError(message)
        key = int(two_m)
        try:
            return self._block_map[key]
        except KeyError:
            message = f"two_m={key} is unavailable; available blocks are {self.two_m_values}"
            logger.error(message)
            raise KeyError(message) from None

    def relative_energies(self, two_m: int) -> NDArray[np.float64]:
        """Get one block's dressed energies relative to energy_zero."""
        return self.block(two_m).relative_energies

    def stark_matrix(self, two_m: int) -> NDArray[np.float64]:
        """Return the permanent-dipole Stark matrix in the block's field-free level basis."""
        block = self.block(two_m)
        level_index, reduced_dipole = _reduced_dipole_matrix(self.monomer, self.dipole_integrals)
        return _dipole_matrix_for_two_m(self.monomer, block.levels, level_index, reduced_dipole, block.two_m)


# ----------------------------------------------------------------------------------------
def available_two_m_values(monomer: SpinMonomerBasis) -> tuple[int, ...]:
    """Return every doubled SF projection admitted by the field-free levels.

    Inputs:
        monomer: SpinMonomerBasis - diatomic fine-structure monomer

    Returns:
        two_m_values: tuple[int, ...] - allowed doubled projections in
            ascending order
    """
    if not monomer.is_diatom:
        raise TypeError("available_two_m_values requires a diatomic SpinMonomerBasis")
    two_f_set = {block.two_f for block in monomer.blocks}
    return tuple(sorted({two_m for two_f in two_f_set for two_m in range(-two_f, two_f + 1, 2)}))


# ----------------------------------------------------------------------------------------
def _reduced_dipole_matrix(
    monomer: SpinMonomerBasis,
    dipole_integrals: NDArray[np.float64],
) -> tuple[dict[FSElectricLevelRef, int], NDArray[np.float64]]:
    """Precompute the m-independent reduced rank-1 dipole matrix <L'||T^(1)||L>."""
    level_index: dict[FSElectricLevelRef, int] = {}
    block_slices: list[slice] = []
    pos = 0
    for block_idx, block in enumerate(monomer.blocks):
        size = int(block.energies.size)
        for tau in range(size):
            level_index[FSElectricLevelRef(block_idx, tau)] = pos + tau
        block_slices.append(slice(pos, pos + size))
        pos += size

    reduced = np.zeros((pos, pos), dtype=np.float64)
    if pos == 0 or not np.any(dipole_integrals != 0.0):
        reduced.setflags(write=False)
        return level_index, reduced

    # Index signed electronic primitive rows by (two_lambda, two_sigma, two_omega) per block.
    elec_by_block: list[dict[tuple[int, int, int], NDArray[np.float64]]] = []
    for block in monomer.blocks:
        coeffs = block.primitive_coefficients
        elec_by_block.append(
            {
                (prim.fs_state.two_lambda, prim.fs_state.two_sigma, prim.fs_state.two_omega): coeffs[row]
                for row, prim in enumerate(block.primitive_states)
            }
        )

    for bi, b_bra in enumerate(monomer.blocks):
        eb = elec_by_block[bi]
        sb = block_slices[bi]
        for bj in range(bi, len(monomer.blocks)):
            b_ket = monomer.blocks[bj]
            if b_bra.parity * b_ket.parity != -1:
                continue
            if abs(b_bra.two_f - b_ket.two_f) > 2 or b_bra.two_f + b_ket.two_f < 2:
                continue
            rad = float(dipole_integrals[b_bra.v, b_ket.v])
            if rad == 0.0:
                continue
            ek = elec_by_block[bj]
            common = eb.keys() & ek.keys()
            if not common:
                continue

            prefactor = rad * sqrt((b_bra.two_f + 1) * (b_ket.two_f + 1))
            acc = np.zeros((b_bra.energies.size, b_ket.energies.size), dtype=np.float64)
            for key in common:
                two_omega = key[2]
                ang = ((-1.0) ** ((b_bra.two_f - two_omega) // 2)) * w3(b_bra.two_f, 2, b_ket.two_f, -two_omega, 0, two_omega)
                if ang != 0.0:
                    acc += ang * np.outer(eb[key], ek[key])
            block_val = prefactor * acc
            sk = block_slices[bj]
            reduced[sb, sk] = block_val
            if bj != bi:
                # <j || T^(1) || j'> = (-1)^(j - j') <j' || T^(1) || j>
                reduced[sk, sb] = ((-1.0) ** ((b_ket.two_f - b_bra.two_f) // 2)) * block_val.T

    reduced.setflags(write=False)
    return level_index, reduced


# ----------------------------------------------------------------------------------------
def _dipole_matrix_for_two_m(
    monomer: SpinMonomerBasis,
    levels: tuple[FSElectricLevelRef, ...],
    level_index: dict[FSElectricLevelRef, int],
    reduced_dipole: NDArray[np.float64],
    two_m: int,
) -> NDArray[np.float64]:
    """Assemble the symmetric permanent-dipole Stark matrix for one fixed two_m."""
    size = len(levels)
    if size == 0 or not np.any(reduced_dipole != 0.0):
        return np.zeros((size, size), dtype=np.float64)

    selected = np.fromiter((level_index[level] for level in levels), dtype=np.intp, count=size)
    sub = reduced_dipole[np.ix_(selected, selected)]
    two_fs = [monomer.blocks[level.block].two_f for level in levels]

    # Evaluate the Wigner 3-j factor once per distinct (two_j', two_j) pair.
    unique_f = sorted(set(two_fs))
    f_to_pos = {two_f: idx for idx, two_f in enumerate(unique_f)}
    n_f = len(unique_f)
    w_table = np.zeros((n_f, n_f), dtype=np.float64)
    for i, jp in enumerate(unique_f):
        phase = (-1.0) ** ((jp - two_m) // 2)
        for j_idx, j in enumerate(unique_f):
            if abs(jp - j) <= 2 and jp + j >= 2:
                w_table[i, j_idx] = phase * w3(jp, 2, j, -two_m, 0, two_m)

    f_idx = np.fromiter((f_to_pos[two_f] for two_f in two_fs), dtype=np.intp, count=size)
    matrix = w_table[np.ix_(f_idx, f_idx)] * sub
    return 0.5 * (matrix + matrix.T)


# ----------------------------------------------------------------------------------------
def build_DiatomFSElectricBasis(
    monomer: SpinMonomerBasis,
    response: ElectricResponseTable | ElectronicElectricResponseTable | str | Path | None = None,
    *,
    electric_strength: float,
    two_m_values: Sequence[int] | None = None,
    energy_zero: float | None = None,
) -> DiatomFSElectricBasis:
    r"""
    Build permanent-dipole electric-field-dressed fine-structure blocks for one diatom.

    Formula:
        Only the axial permanent electric dipole interaction is included:

        H_d = -E_field * mu_z(r) * D_{00}^{1*}(omega) = -E_field * mu_z(r) * cos(theta_SF).

        Higher-order polarizability and hyperpolarizability columns are read
        but ignored by this first-version Hamiltonian. A scalar response table
        or every component of a state-resolved response table must share the
        same mu_z(r); mismatched permanent dipoles are rejected.

        For every requested two_m, all field-free levels with |m| <= j and
        matching projection parity are retained. Because the fixed-m
        Hamiltonian satisfies the exact xz-mirror relation

        H^(-m) = D H^(+m) D,    D_L = epsilon_L (-1)^(j_L - |m|),

        only non-negative |two_m| blocks are diagonalized; negative two_m
        blocks reuse the same eigenvalues and mirror-signed eigenvectors.

        Diagonalize relative to the lowest field-free block reference
        energy, independently of the input monomer energy zero. Compute
        relative thresholds from these eigenvalues before adding back the
        absolute reference for output. When ``energy_zero`` is None, the
        reported zero is the lowest dressed energy across all available
        projections.

    Inputs:
        monomer: SpinMonomerBasis - field-free diatomic fine-structure basis
            without nuclear spin
        response: ElectricResponseTable | ElectronicElectricResponseTable |
            str | Path | None - response table, state-resolved table,
            scalar/resolved CSV path, or None for a zero response
        electric_strength: float - electric-field strength in atomic units
        two_m_values: Sequence[int] | None - doubled SF projections to build;
            None builds every projection admitted by the field-free levels
        energy_zero: float | None - common absolute energy zero; None uses the
            lowest field-dressed monomer eigenenergy

    Returns:
        basis: DiatomFSElectricBasis - dressed blocks grouped by two_m
    """
    if not isinstance(monomer, SpinMonomerBasis) or not monomer.is_diatom:
        message = "Fine-structure electric monomer construction requires a diatomic SpinMonomerBasis"
        logger.error(message)
        raise TypeError(message)
    if monomer.nuclear is not None:
        message = "Fine-structure electric monomer construction currently requires nuclear spin to be omitted"
        logger.error(message)
        raise ValueError(message)
    strength = float(electric_strength)
    if not isfinite(strength):
        message = f"electric_strength must be finite, but got {electric_strength}"
        logger.error(message)
        raise ValueError(message)

    if response is None:
        response_table: ElectricResponseTable | ElectronicElectricResponseTable | None = None
    elif isinstance(response, str | Path):
        response_table = load_response_csv(response)
    elif isinstance(response, ElectricResponseTable | ElectronicElectricResponseTable):
        response_table = response
    else:
        message = "response must be an ElectricResponseTable, ElectronicElectricResponseTable, a CSV path, or None"
        logger.error(message)
        raise TypeError(message)

    available = available_two_m_values(monomer)
    if two_m_values is None:
        requested = available
    else:
        if any(isinstance(value, bool) or not isinstance(value, Integral) for value in two_m_values):
            raise ValueError("two_m_values must contain integers")
        requested = tuple(sorted({int(value) for value in two_m_values}))
    unknown = tuple(value for value in requested if value not in available)
    if unknown:
        message = f"two_m values {unknown} are unavailable; available values are {available}"
        logger.error(message)
        raise ValueError(message)
    if not requested:
        message = "No field-dressed fine-structure blocks survived the projection selection"
        logger.error(message)
        raise ValueError(message)

    wavefunctions = monomer.vib.wavefunctions  # shape (n_podvr, n_v)
    if response_table is None or strength == 0.0:
        mu_z = np.zeros(wavefunctions.shape[0], dtype=np.float64)
    else:
        grids = monomer.vib.grids
        if isinstance(response_table, ElectricResponseTable):
            mu_z = response_table.evaluate(grids).mu_z
        else:
            mu_z = response_table.table(response_table.two_lambda_values[0]).evaluate(grids).mu_z
            for two_lambda in response_table.two_lambda_values[1:]:
                candidate = response_table.table(two_lambda).evaluate(grids).mu_z
                if not np.allclose(candidate, mu_z, rtol=1e-12, atol=1e-15):
                    message = "All electronic response components must share the same mu_z in the permanent-dipole model"
                    logger.error(message)
                    raise ValueError(message)

    dipole_integrals = np.einsum("gv,g,gw->vw", wavefunctions, -strength * mu_z, wavefunctions, optimize=True)
    dipole_integrals = 0.5 * (dipole_integrals + dipole_integrals.T)

    level_index, reduced_dipole = _reduced_dipole_matrix(monomer, dipole_integrals)
    has_stark = bool(np.any(reduced_dipole != 0.0))

    common_reference = min(block.reference_energy for block in monomer.blocks)

    # Cache solved non-negative |two_m| blocks: (levels, eigenvalues_relative, eigenvectors_pos)
    solved_pos: dict[int, tuple[tuple[FSElectricLevelRef, ...], NDArray[np.float64], NDArray[np.float64]]] = {}

    def solve_nonneg(abs_two_m: int) -> tuple[tuple[FSElectricLevelRef, ...], NDArray[np.float64], NDArray[np.float64]]:
        if abs_two_m in solved_pos:
            return solved_pos[abs_two_m]
        selected = [
            (float(block.reference_energy - common_reference) + float(relative), FSElectricLevelRef(block_idx, tau))
            for block_idx, block in enumerate(monomer.blocks)
            if abs_two_m <= block.two_f and (block.two_f - abs_two_m) % 2 == 0
            for tau, relative in enumerate(block.relative_energies)
        ]
        selected.sort(key=lambda entry: (entry[0], entry[1].block, entry[1].tau))
        levels = tuple(entry[1] for entry in selected)
        level_energies = np.asarray([entry[0] for entry in selected], dtype=np.float64)

        if not has_stark:
            eigenvalues = level_energies
            eigenvectors = np.eye(len(levels), dtype=np.float64)
        else:
            stark = _dipole_matrix_for_two_m(monomer, levels, level_index, reduced_dipole, abs_two_m)
            hamiltonian = np.diag(level_energies) + stark
            hamiltonian = 0.5 * (hamiltonian + hamiltonian.T)
            eigenvalues, eigenvectors = np.linalg.eigh(hamiltonian)
            eigenvectors = phase_fix(eigenvectors)

        result = (levels, eigenvalues, eigenvectors)
        solved_pos[abs_two_m] = result
        return result

    if energy_zero is None:
        available_nonneg = tuple(sorted({abs(two_m) for two_m in available}))
        zero_relative = min(float(solve_nonneg(abs_two_m)[1][0]) for abs_two_m in available_nonneg)
        zero = common_reference + zero_relative
    else:
        zero = float(energy_zero)
        if not isfinite(zero):
            raise ValueError("energy_zero must be finite")
        zero_relative = zero - common_reference

    blocks: list[DiatomFSElectricBlock] = []
    for two_m in requested:
        abs_two_m = abs(two_m)
        levels, eigenvalues, eigenvectors_pos = solve_nonneg(abs_two_m)
        if two_m < 0:
            mirror_signs = np.asarray(
                [monomer.blocks[level.block].parity * ((-1) ** ((monomer.blocks[level.block].two_f - abs_two_m) // 2)) for level in levels],
                dtype=np.float64,
            )
            eigenvectors = mirror_signs[:, None] * eigenvectors_pos
        else:
            eigenvectors = eigenvectors_pos

        blocks.append(
            DiatomFSElectricBlock(
                two_m=two_m,
                levels=levels,
                energies=common_reference + eigenvalues,
                relative_energies=eigenvalues - zero_relative,
                coefficients=eigenvectors,
            )
        )

    logger.debug(
        "Prepared {} field-dressed fine-structure blocks ({} dressed states) at electric_strength={:.6g} a.u.",
        len(blocks),
        sum(block.n_state for block in blocks),
        strength,
    )
    return DiatomFSElectricBasis(
        monomer=monomer,
        blocks=tuple(blocks),
        energy_zero=zero,
        electric_strength=strength,
        response_table=response_table,
        dipole_integrals=dipole_integrals,
    )


# ----------------------------------------------------------------------------------------
