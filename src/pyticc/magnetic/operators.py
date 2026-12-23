"""Exact reduced magnetic-dipole matrix elements and prepared monomer Zeeman operators."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import cache
from math import sqrt
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from pyticc.constants import BOHR_MAGNETON_AU as MU_B
from pyticc.constants import NUCLEAR_MAGNETON_AU as MU_N
from pyticc.magnetic.constants import (
    AtomZeemanConstants,
    DiatomZeemanConstants,
    DiatomZeemanConstantsTable,
    _finite_real,
    load_zeeman_constants_csv,
)
from pyticc.spin.atom import AtomFSBasis, atomic_reduced_element
from pyticc.spin.diatom import DiatomFSBasis, FSLevelBlock, FSState
from pyticc.spin.level import SpinLevelRef
from pyticc.spin.monomer import SpinCoupledState, SpinMonomerBasis
from pyticc.spin.nuclear import NuclearSpinSpec, nuclear_reduced_element, w6

DiatomZeemanInput = DiatomZeemanConstants | DiatomZeemanConstantsTable | Sequence[DiatomZeemanConstants] | str | Path
MagneticConstantsInput = AtomZeemanConstants | DiatomZeemanInput


def w3_rank1(two_jp: int, two_j: int, two_mp: int, two_q: int, two_m: int) -> float:
    """Exact closed-form Wigner 3-j (jp, 1, j; mp, q, m) for doubled arguments (two_q in {-2, 0, 2})."""
    if two_mp + two_q + two_m != 0:
        return 0.0
    if abs(two_jp - two_j) > 2 or two_jp + two_j < 2:
        return 0.0
    if abs(two_mp) > two_jp or abs(two_m) > two_j:
        return 0.0
    if (two_jp - two_mp) % 2 or (two_j - two_m) % 2:
        return 0.0
    sign = 1.0
    if two_jp < two_j:
        if ((two_jp + two_j) // 2 + 1) % 2:
            sign = -sign
        two_jp, two_j = two_j, two_jp
        two_mp, two_m = two_m, two_mp
    if two_q == -2:
        if ((two_jp + two_j) // 2 + 1) % 2:
            sign = -sign
        two_mp, two_q, two_m = -two_mp, 2, -two_m
    j = two_j * 0.5
    m = two_m * 0.5
    phase = -1.0 if ((two_j - two_m) // 2) % 2 else 1.0
    if two_jp == two_j:
        denom = sqrt(j * (j + 1.0) * (two_j + 1))
        if two_q == 0:
            return sign * phase * m / denom
        return sign * phase * sqrt((j - m) * (j + m + 1.0) * 0.5) / denom
    denom = sqrt((j + 1.0) * (two_j + 1) * (two_j + 3))
    if two_q == 0:
        return -sign * phase * sqrt((j + 1.0 - m) * (j + 1.0 + m)) / denom
    return sign * phase * sqrt((j + m + 1.0) * (j + m + 2.0) * 0.5) / denom


def atom_electronic_magnetic_reduced(
    fs: AtomFSBasis,
    two_j_bra: int,
    two_j_ket: int,
    constants: AtomZeemanConstants,
) -> float:
    r"""Reduce the atomic electronic magnetic moment in a normalized LS term.

    Formula:
        mu = -mu_B (g_L L + g_S S), with mu_B = 1/2 in atomic units.
        For j = L + S (vector coupling), the L contribution before scaling is
        (-1)^(L+S+j+1) sqrt[(2j'+1)(2j+1)L(L+1)(2L+1)] {L j' S; j L 1}.
        For S use (-1)^(L+S+j'+1), S(S+1)(2S+1) and {S j' L; j S 1}.
        Braces denote Wigner 6-j symbols. Angular momenta are in hbar units.

    Inputs:
        fs: atomic basis with fixed orbital L and spin S
        two_j_bra, two_j_ket: twice j' and j, from |L-S| through L+S in unit steps of j
        constants: dimensionless orbital and spin factors

    Returns:
        Reduced moment <j'||mu||j> in Hartree per atomic unit of field.
    """
    if not isinstance(constants, AtomZeemanConstants):
        raise TypeError("Atomic magnetic reduced elements require AtomZeemanConstants")
    if abs(two_j_bra - two_j_ket) > 2 or two_j_bra + two_j_ket < 2:
        return 0.0
    orbital = atomic_reduced_element(fs.two_L, fs.two_S, two_j_bra, two_j_ket, "orbital")
    spin = atomic_reduced_element(fs.two_L, fs.two_S, two_j_bra, two_j_ket, "spin")
    return -MU_B * (constants.g_L * orbital + constants.g_S * spin)


def diatom_primitive_magnetic_reduced(
    bra: FSState,
    ket: FSState,
    constants: DiatomZeemanConstants,
) -> float:
    r"""Reduce the electronic and rotational moment in signed Hund case (a) states.

    Formula:
        Write a normalized ket as (v,j,Lambda,S,Sigma,Omega), Omega = Lambda + Sigma.
        Primes denote the bra. The matrix element vanishes unless v and S agree.
        For rank one define the angular factors (parentheses are Wigner 3-j symbols)
        D_q(x,y) = (-1)^(j'-x) sqrt[(2j'+1)(2j+1)] (j' 1 j; -x q y),
        A_q(k,x,y) = (-1)^(k-x) sqrt[k(k+1)(2k+1)] (k 1 k; -x q y).
        Set D_q = D_q(Omega',Omega), S_q = A_q(S,Sigma',Sigma), and
        d = delta(Sigma',Sigma). For Lambda' = Lambda the moment divided by -mu_B is

            -g_r delta(bra,ket) sqrt[j(j+1)(2j+1)]
            + (g_L+g_r) Lambda d D_0
            + sum_{q=-1,0,1} [g_S+g_r+g_l (1-delta(q,0))] D_q S_q.

        For Lambda' = Lambda - 2q with q = +/-1, set x = Omega - q and use

            (g_l_prime-g_r_e_prime) D_{-q} S_q
            - g_r_e_prime d A_{-q}(j',Omega',x) D_{-q}(x,Omega).

        All other entries vanish. Projections run from minus to plus the
        corresponding angular momentum in unit steps. Angular momenta use hbar units.

    Inputs:
        bra, ket: signed primitive states with doubled angular labels
        constants: dimensionless Zeeman factors for this vibrational manifold

    Returns:
        Reduced moment in Hartree per atomic unit of field, with mu_B = 1/2.
    """
    if not isinstance(constants, DiatomZeemanConstants):
        raise TypeError("Diatomic primitive magnetic reduced elements require DiatomZeemanConstants")
    two_jp, two_j = bra.two_j, ket.two_j
    if bra.v != ket.v or bra.two_S != ket.two_S or abs(two_jp - two_j) > 2 or two_jp + two_j < 2:
        return 0.0

    two_S = ket.two_S
    two_omega_p, two_omega = bra.two_omega, ket.two_omega
    two_lambda_p, two_lambda = bra.two_lambda, ket.two_lambda
    two_sigma_p, two_sigma = bra.two_sigma, ket.two_sigma
    prefactor = sqrt((two_jp + 1) * (two_j + 1))
    j_phase = -1.0 if ((two_jp - two_omega_p) // 2) % 2 else 1.0
    spin_reduced = sqrt(two_S * 0.5 * (two_S * 0.5 + 1.0) * (two_S + 1)) if two_S > 0 else 0.0
    spin_phase = -1.0 if ((two_S - two_sigma_p) // 2) % 2 else 1.0

    q_factor = 0.0
    if two_lambda_p == two_lambda:
        if bra == ket and constants.g_r != 0.0:
            j = two_j * 0.5
            q_factor -= constants.g_r * sqrt(j * (j + 1.0) * (two_j + 1))
        if two_sigma_p == two_sigma and two_omega_p == two_omega and two_lambda != 0:
            q_factor += (
                j_phase * prefactor * (two_lambda * 0.5) * (constants.g_L + constants.g_r) * w3_rank1(two_jp, two_j, -two_omega_p, 0, two_omega)
            )
        if spin_reduced != 0.0:
            two_q = two_sigma_p - two_sigma
            if abs(two_q) <= 2 and two_omega_p - two_omega == two_q:
                g_q = constants.g_S + constants.g_r + (0.0 if two_q == 0 else constants.g_l)
                if g_q != 0.0:
                    q_factor += (
                        j_phase
                        * prefactor
                        * g_q
                        * w3_rank1(two_jp, two_j, -two_omega_p, two_q, two_omega)
                        * spin_phase
                        * w3_rank1(two_S, two_S, -two_sigma_p, two_q, two_sigma)
                        * spin_reduced
                    )

    if constants.g_l_prime != 0.0 or constants.g_r_e_prime != 0.0:
        for q in (-1, 1):
            if two_lambda_p != two_lambda - 4 * q:
                continue
            g_eff = constants.g_l_prime - constants.g_r_e_prime
            if g_eff != 0.0 and spin_reduced != 0.0:
                q_factor += (
                    g_eff
                    * j_phase
                    * prefactor
                    * w3_rank1(two_jp, two_j, -two_omega_p, -2 * q, two_omega)
                    * spin_phase
                    * w3_rank1(two_S, two_S, -two_sigma_p, 2 * q, two_sigma)
                    * spin_reduced
                )
            if two_sigma_p == two_sigma and constants.g_r_e_prime != 0.0:
                omega_minus_q_twice = two_omega - 2 * q
                jp = two_jp * 0.5
                mid_phase = -1.0 if ((two_jp - omega_minus_q_twice) // 2) % 2 else 1.0
                q_factor -= (
                    constants.g_r_e_prime
                    * j_phase
                    * w3_rank1(two_jp, two_jp, -two_omega_p, -2 * q, omega_minus_q_twice)
                    * sqrt(jp * (jp + 1.0) * (two_jp + 1))
                    * mid_phase
                    * prefactor
                    * w3_rank1(two_jp, two_j, -omega_minus_q_twice, -2 * q, two_omega)
                )
    return -MU_B * q_factor


def _resolve_diatom_zeeman(
    monomer: SpinMonomerBasis,
    constants: DiatomZeemanInput,
) -> dict[int, DiatomZeemanConstants]:
    if not monomer.is_diatom:
        raise TypeError("Diatom Zeeman constants require a diatomic SpinMonomerBasis")
    fs = monomer.fs
    assert isinstance(fs, DiatomFSBasis)
    levels = sorted({block.v for block in monomer.blocks})
    supplied: DiatomZeemanConstants | DiatomZeemanConstantsTable | Sequence[DiatomZeemanConstants]
    supplied = load_zeeman_constants_csv(constants) if isinstance(constants, str | Path) else constants
    if isinstance(supplied, DiatomZeemanConstants):
        return {v: supplied for v in levels}
    if isinstance(supplied, DiatomZeemanConstantsTable):
        return {v: supplied.for_v(v) for v in levels}
    seq = tuple(supplied)
    if len(seq) == fs.vib.energies.size:
        return {v: seq[v] for v in levels}
    if len(seq) == len(levels):
        return {v: seq[i] for i, v in enumerate(levels)}
    raise ValueError(f"Expected {len(levels)} (or {fs.vib.energies.size}) Zeeman constant sets, but got {len(seq)}")


def _diatom_fs_block_matrix(
    left: FSLevelBlock,
    right: FSLevelBlock,
    constants: DiatomZeemanConstants,
) -> NDArray[np.float64]:
    """Project all primitive Zeeman elements between two fixed-(v, j, parity) FSLevelBlocks."""
    if left.v != right.v or left.parity != right.parity or abs(left.two_j - right.two_j) > 2 or left.two_j + right.two_j < 2:
        return np.zeros((left.coefficients.shape[1], right.coefficients.shape[1]), dtype=np.float64)
    prim = np.array(
        [[diatom_primitive_magnetic_reduced(b, k, constants) for k in right.primitive_states] for b in left.primitive_states],
        dtype=np.float64,
    )
    c_left = left.transform @ left.coefficients
    c_right = right.transform @ right.coefficients
    return c_left.T @ prim @ c_right


def diatom_fs_magnetic_reduced(
    fs: DiatomFSBasis,
    bra_block: int,
    bra_tau: int,
    ket_block: int,
    ket_tau: int,
    per_v_constants: DiatomZeemanConstantsTable | DiatomZeemanConstants | Mapping[int, DiatomZeemanConstants] | Sequence[DiatomZeemanConstants],
) -> float:
    r"""Project the signed primitive moment onto fine-structure eigenlevels.

    Formula:
        M = C_bra^T mu C_ket, C = transform @ coefficients.
        Columns of C are normalized eigenvectors in primitive order.
        The moment mu conserves vibration and inversion parity.

    Inputs:
        fs: field-free diatom basis
        bra_block, ket_block: zero-based indices into fs.blocks
        bra_tau, ket_tau: zero-based energy ranks in the selected blocks
        per_v_constants: common factors or factors indexed by vibration

    Returns:
        M[bra_tau, ket_tau] in Hartree per atomic unit of field.
    """
    if not isinstance(fs, DiatomFSBasis):
        raise TypeError("Fine-structure magnetic projection requires a DiatomFSBasis")
    left: FSLevelBlock = fs.blocks[bra_block]
    right: FSLevelBlock = fs.blocks[ket_block]
    if left.v != right.v or left.parity != right.parity:
        return 0.0
    if isinstance(per_v_constants, DiatomZeemanConstantsTable):
        constants = per_v_constants.for_v(left.v)
    elif isinstance(per_v_constants, DiatomZeemanConstants):
        constants = per_v_constants
    elif isinstance(per_v_constants, Mapping):
        constants = per_v_constants[left.v]
    else:
        seq = tuple(per_v_constants)
        if len(seq) == fs.vib.energies.size:
            constants = seq[left.v]
        else:
            raise ValueError("Sequence Zeeman constants must align with DiatomFSBasis.vib.energies")
    return float(_diatom_fs_block_matrix(left, right, constants)[bra_tau, ket_tau])


def nuclear_magnetic_reduced(
    nuclear: NuclearSpinSpec | None,
    two_I_bra: int,
    two_I_ket: int,
    g_I: tuple[float, ...],
) -> float:
    r"""Reduce the nuclear magnetic moment in the coupled nuclear spin basis.

    Formula:
        <I'||mu_n||I> = mu_N sum_s g_I[s] <I'||I_s^(1)||I>.
        I_s acts on site s in a normalized one- or two-spin state of total
        spin I in hbar units. The rank-one triangle rule is |I'-I| <= 1 <= I'+I.

    Inputs:
        nuclear: ordered nuclear spins, or None for a spinless monomer
        two_I_bra, two_I_ket: twice the bra and ket nuclear spins
        g_I: signed factors in site order, relative to the nuclear magneton mu_N

    Returns:
        Reduced nuclear moment in Hartree per atomic unit of field.
    """
    if nuclear is None:
        return 0.0
    if len(g_I) != nuclear.n_sites:
        raise ValueError(f"Expected {nuclear.n_sites} nuclear g factors, but got {len(g_I)}")
    factors = tuple(_finite_real(value, "g_I") for value in g_I)
    if nuclear.exchange_parity is not None and factors[0] != factors[1]:
        raise ValueError("Identical-nucleus exchange requires equal nuclear g factors")
    if abs(two_I_bra - two_I_ket) > 2 or two_I_bra + two_I_ket < 2:
        return 0.0
    total = 0.0
    for site, factor in enumerate(factors, start=1):
        if factor:
            total += factor * nuclear_reduced_element(nuclear, two_I_bra, two_I_ket, nucleus=site, rank=1)
    return MU_N * total


@dataclass(frozen=True)
class PreparedMagneticBlock:
    """Field-independent reduced Zeeman matrix for one fixed (v, parity) sector.

    Members:
        v: vibrational index, or None for atoms
        parity: inversion eigenvalue +1 or -1
        levels: ordered field-free eigenlevel references
        matrix: read-only (n_level, n_level) reduced moments in atomic units
    """

    v: int | None
    parity: int
    levels: tuple[SpinLevelRef, ...]
    matrix: NDArray[np.float64]
    _level_index: dict[SpinLevelRef, int] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        values = np.array(self.matrix, dtype=np.float64, copy=True)
        if values.shape != (len(self.levels), len(self.levels)):
            raise ValueError(f"Prepared magnetic matrix shape {values.shape} does not match {len(self.levels)} levels")
        if not np.all(np.isfinite(values)):
            raise ValueError("Prepared magnetic matrix must be finite")
        values.setflags(write=False)
        object.__setattr__(self, "matrix", values)
        object.__setattr__(self, "_level_index", {level: idx for idx, level in enumerate(self.levels)})

    def index(self, level: SpinLevelRef) -> int:
        """Return the row or column assigned to a field-free level."""
        try:
            return self._level_index[level]
        except KeyError:
            raise KeyError(f"Level {level} is not present in the prepared (v={self.v}, parity={self.parity:+d}) block") from None


@dataclass(frozen=True)
class PreparedMagneticOperator:
    """Field-independent monomer magnetic-dipole operator cached by (v, parity).

    Members:
        monomer: field-free basis defining all indices
        blocks: reduced moments keyed by vibration and inversion parity
    """

    monomer: SpinMonomerBasis
    blocks: Mapping[tuple[int | None, int], PreparedMagneticBlock]
    _subblock_cache: dict[tuple[int, int, tuple[int, ...]], tuple[tuple[SpinLevelRef, ...], NDArray[np.float64], float, NDArray[np.float64]]] = field(
        default_factory=dict,
        init=False,
        repr=False,
        compare=False,
    )

    def block(self, v: int | None, parity: int) -> PreparedMagneticBlock:
        """Return the reduced moment block for one vibration and parity."""
        try:
            return self.blocks[(v, parity)]
        except KeyError:
            available = tuple(sorted(self.blocks))
            raise KeyError(f"No prepared magnetic block for (v={v}, parity={parity:+d}); available: {available}") from None


def _field_free_levels(
    monomer: SpinMonomerBasis,
    block_indices: Sequence[int],
) -> tuple[SpinLevelRef, ...]:
    entries: list[tuple[float, int, int, SpinLevelRef]] = []
    for block_index in block_indices:
        block = monomer.blocks[block_index]
        for tau, relative in enumerate(block.relative_energies):
            energy = (block.reference_energy - monomer.energy_zero) + float(relative)
            entries.append((energy, block_index, tau, SpinLevelRef(block_index, tau)))
    entries.sort(key=lambda item: (item[0], item[1], item[2]))
    return tuple(item[3] for item in entries)


def _fs_two_j(monomer: SpinMonomerBasis, state: SpinCoupledState) -> int:
    fs = monomer.fs
    if isinstance(fs, AtomFSBasis):
        return fs.two_j_levels[state.fs_block]
    assert isinstance(fs, DiatomFSBasis)
    return fs.blocks[state.fs_block].two_j


def monomer_magnetic_reduced_matrix(
    monomer: SpinMonomerBasis,
    constants: MagneticConstantsInput,
) -> PreparedMagneticOperator:
    r"""Recouple electronic and nuclear moments into hyperfine eigenlevels.

    Formula:
        In normalized |(a j,I) f> states, let a label the remaining electronic
        and vibrational indices and let p = sqrt[(2f'+1)(2f+1)]. Then

        M = p delta(I',I) (-1)^(j'+I+f+1) {j' f' I; f j 1} <a'j'||mu_e||aj>
          + p delta(a',a) delta(j',j) (-1)^(j+I+f'+1) {I' f' j; f I 1} <I'||mu_n||I>.

        Braces are Wigner 6-j symbols. The electronic term includes rotation
        for diatoms. Each f runs from |j-I| to j+I in unit steps. The stored
        block is C_bra^T M C_ket with normalized hyperfine eigenvectors C.

    Inputs:
        monomer: field-free spin basis, with angular momenta in hbar units
        constants: atomic factors or vibrationally resolved diatom factors

    Returns:
        Prepared operator grouped by (v, parity), with rows for bra levels and
        columns for ket levels in Hartree per atomic unit of field.
    """
    if not isinstance(monomer, SpinMonomerBasis):
        raise TypeError("monomer_magnetic_reduced_matrix requires a SpinMonomerBasis")
    fs = monomer.fs
    if monomer.is_atom:
        if not isinstance(constants, AtomZeemanConstants):
            raise TypeError("Atomic monomer Zeeman operator requires AtomZeemanConstants")
        if not isinstance(fs, AtomFSBasis):
            raise TypeError("Atomic SpinMonomerBasis must hold an AtomFSBasis")
        atom_constants = constants
        diatom_constants: dict[int, DiatomZeemanConstants] = {}
        g_I: tuple[float, ...] = (atom_constants.g_I,)
    else:
        if not isinstance(fs, DiatomFSBasis):
            raise TypeError("Diatomic SpinMonomerBasis must hold a DiatomFSBasis")
        diatom_constants = _resolve_diatom_zeeman(monomer, constants)  # type: ignore[arg-type]
        g_I = next(iter(diatom_constants.values())).g_I

    @cache
    def diatom_block_reduced(bra_fs: int, ket_fs: int) -> NDArray[np.float64]:
        assert isinstance(fs, DiatomFSBasis)
        left_b = fs.blocks[bra_fs]
        right_b = fs.blocks[ket_fs]
        return _diatom_fs_block_matrix(left_b, right_b, diatom_constants[left_b.v])

    @cache
    def fs_reduced(bra_fs: int, bra_tau: int, ket_fs: int, ket_tau: int) -> float:
        if monomer.is_atom:
            assert isinstance(fs, AtomFSBasis)
            return atom_electronic_magnetic_reduced(fs, fs.two_j_levels[bra_fs], fs.two_j_levels[ket_fs], atom_constants)
        return float(diatom_block_reduced(bra_fs, ket_fs)[bra_tau, ket_tau])

    @cache
    def nuclear_reduced(two_I_bra: int, two_I_ket: int, v_code: int) -> float:
        if monomer.nuclear is None:
            return 0.0
        local_g = g_I if monomer.is_atom else (diatom_constants[v_code].g_I if v_code >= 0 else g_I)
        return nuclear_magnetic_reduced(monomer.nuclear, two_I_bra, two_I_ket, local_g)

    group_blocks: dict[tuple[int | None, int], list[int]] = {}
    for block_index, block in enumerate(monomer.blocks):
        group_blocks.setdefault((block.v, block.parity), []).append(block_index)

    prepared_blocks: dict[tuple[int | None, int], PreparedMagneticBlock] = {}
    for (v_key, parity), block_indices in sorted(group_blocks.items(), key=lambda item: ((item[0][0] is not None, item[0][0] or 0), item[0][1])):
        levels = _field_free_levels(monomer, block_indices)
        n_levels = len(levels)
        matrix = np.zeros((n_levels, n_levels), dtype=np.float64)
        level_row = {level: index for index, level in enumerate(levels)}
        rows_by_block = {
            block_index: np.asarray(
                [level_row[SpinLevelRef(block_index, tau)] for tau in range(len(monomer.blocks[block_index].relative_energies))],
                dtype=np.intp,
            )
            for block_index in block_indices
        }

        # Compute only upper-triangle (left_pos <= right_pos) and fill transpose by exact
        # reduced-matrix Hermiticity: <f'||mu^(1)||f> = (-1)^(f'-f) <f||mu^(1)||f'>.
        for left_pos, left_index in enumerate(block_indices):
            left = monomer.blocks[left_index]
            n_left = len(left.coupled_states)
            left_two_js = tuple(_fs_two_j(monomer, state) for state in left.coupled_states)
            for right_pos in range(left_pos, len(block_indices)):
                right_index = block_indices[right_pos]
                right = monomer.blocks[right_index]
                if abs(left.two_f - right.two_f) > 2 or left.two_f + right.two_f < 2:
                    continue
                n_right = len(right.coupled_states)
                right_two_js = tuple(_fs_two_j(monomer, state) for state in right.coupled_states)
                f_prefactor = sqrt((left.two_f + 1) * (right.two_f + 1))
                coupling = np.zeros((n_left, n_right), dtype=np.float64)
                for row, bra in enumerate(left.coupled_states):
                    two_j_p = left_two_js[row]
                    two_I_p = bra.two_I
                    for col, ket in enumerate(right.coupled_states):
                        two_j = right_two_js[col]
                        two_I = ket.two_I
                        value = 0.0
                        if two_I_p == two_I and abs(two_j_p - two_j) <= 2 and two_j_p + two_j >= 2:
                            el = fs_reduced(bra.fs_block, bra.tau_fs, ket.fs_block, ket.tau_fs)
                            if el != 0.0:
                                sign = -1.0 if ((two_j_p + two_I + right.two_f) // 2 + 1) % 2 else 1.0
                                value += sign * f_prefactor * w6(two_j_p, left.two_f, two_I, right.two_f, two_j, 2) * el
                        if bra.fs_block == ket.fs_block and bra.tau_fs == ket.tau_fs and abs(two_I_p - two_I) <= 2 and two_I_p + two_I >= 2:
                            v_code = -1 if monomer.is_atom else (0 if right.v is None else right.v)
                            nuc = nuclear_reduced(two_I_p, two_I, v_code)
                            if nuc != 0.0:
                                sign = -1.0 if ((two_j_p + two_I + left.two_f) // 2 + 1) % 2 else 1.0
                                value += sign * f_prefactor * w6(two_I_p, left.two_f, two_j_p, right.two_f, two_I, 2) * nuc
                        coupling[row, col] = value
                block_matrix = left.coefficients.T @ coupling @ right.coefficients
                rows_l = rows_by_block[left_index]
                rows_r = rows_by_block[right_index]
                matrix[np.ix_(rows_l, rows_r)] = block_matrix
                if left_pos != right_pos:
                    herm_sign = -1.0 if ((right.two_f - left.two_f) // 2) % 2 else 1.0
                    matrix[np.ix_(rows_r, rows_l)] = herm_sign * block_matrix.T

        prepared_blocks[(v_key, parity)] = PreparedMagneticBlock(v_key, parity, levels, matrix)
    return PreparedMagneticOperator(monomer, prepared_blocks)


def prepare_magnetic_operator(
    monomer: SpinMonomerBasis,
    constants: MagneticConstantsInput,
) -> PreparedMagneticOperator:
    """Precompute the field-independent reduced magnetic operator for a monomer."""
    return monomer_magnetic_reduced_matrix(monomer, constants)
