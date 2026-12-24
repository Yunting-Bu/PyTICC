"""Electric-field-dressed atomic and diatomic eigenstates."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from math import isfinite, sqrt
from numbers import Integral
from pathlib import Path

import numpy as np
from loguru import logger
from numpy.typing import ArrayLike, NDArray

from pyticc.basis.dvr import phase_fix
from pyticc.basis.monomer.axial import Axial
from pyticc.constants import ElectricFieldUnit, electric_field_to_au
from pyticc.electric import ElectricResponseTable, ElectronicElectricResponseTable, load_response_csv
from pyticc.quantum import doubled
from pyticc.spin.level import SpinLevelRef
from pyticc.spin.monomer import Monomer
from pyticc.spin.nuclear import w3, w6


# ----------------------------------------------------------------------------------------
def _readonly_array(values: ArrayLike, dtype: np.dtype | type = np.float64) -> NDArray:
    array = np.array(values, dtype=dtype, copy=True)
    array.setflags(write=False)
    return array


# ----------------------------------------------------------------------------------------
@dataclass(frozen=True)
class ElectricBlock:
    r"""
    One fixed-two_m electric-field-dressed fine-structure block.

    Formula:
        H_S = sum_{kq} U_{kq}(r) D^{k*}_{0q}, k = 0,...,3 and q = 0 or ±2.
        For I=0 and normalized field-free levels L = (block, tau) with |m| <= j_L,
        the matrix element of each term in Hartree is

        (-1)^(j'-m) (j' k j; -m 0 m) <v'|U_{kq}|v> sqrt[(2j'+1)(2j+1)]
        * sum_{xi',xi} c_{xi'}^(L') c_xi^L (-1)^(j'-Omega') (j' k j; -Omega' q Omega),

        where xi labels signed Hund (a) components with equal spin projection,
        Omega' - Omega = Lambda' - Lambda = q,
        parentheses denote Wigner 3-j symbols and epsilon' epsilon = (-1)^k.
        For nuclear spin I, recouple the reduced tensor to f before applying
        the space-fixed 3-j symbol with projection m_f. Diagonalization gives

        |alpha two_m> = sum_L d_{L alpha}^{(m)} |L two_m>,

        with alpha in ascending dressed-energy order. For two_m < 0, the
        eigenvectors follow the exact xz-mirror relation

        d_{L alpha}^{(-m)} = epsilon_L (-1)^(f_L - |m|) d_{L alpha}^{(+|m|)}.

    Members:
        two_m: int - twice the conserved SF projection
        levels: tuple[SpinLevelRef, ...] - field-free levels in
            ascending field-free energy order
        energies: NDArray[np.float64] - absolute dressed energies, shape (D,)
        relative_energies: NDArray[np.float64] - energies minus the monomer
            energy zero, shape (D,)
        coefficients: NDArray[np.float64] - expansion d_{L alpha}, shape
            (n_levels, D)
    """

    two_m: int
    levels: tuple[SpinLevelRef, ...]
    energies: NDArray[np.float64]
    relative_energies: NDArray[np.float64]
    _coefficients: NDArray[np.float64] | None = field(default=None, repr=False)

    @property
    def coefficients(self) -> NDArray[np.float64]:
        """Return the expansion matrix, materializing an atomic identity only on demand."""
        if self._coefficients is not None:
            return self._coefficients
        identity = np.eye(self.n_state)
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
        if self._coefficients is not None:
            coefficients = _readonly_array(self._coefficients)
            if coefficients.shape != (n, n):
                raise ValueError(f"coefficients must have shape ({n}, {n}), but got {coefficients.shape}")
            object.__setattr__(self, "_coefficients", coefficients)

    @property
    def m(self) -> float:
        """Return the signed projection on the field axis."""
        return self.two_m / 2

    @property
    def n_state(self) -> int:
        """Return the number of dressed states in this block."""
        return int(self.energies.size)


# ----------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Electric:
    r"""
    Atomic or diatomic eigenstates in an electric field, grouped by projection.

    Without custom terms a fixed-parity atom retains its field-free energies
    and identity expansion, so its blocks can be reused at every strength.

    Members:
        monomer: Monomer - underlying field-free fine-structure basis
        blocks: tuple[ElectricBlock, ...] - dressed blocks in ascending
            two_m order
        energy_zero: float - common absolute energy zero, in atomic units
        axial: additional fixed-m interactions in Hartree
        electric_strength: float | None - signed field in atomic units, or None for a field-independent atom shared across a scan
        response_table: ElectricResponseTable | ElectronicElectricResponseTable |
            None - electric response data through first hyperpolarizability
        dipole_integrals: NDArray[np.float64] | None - diatomic vibrational matrix elements
            <v'|-E_field mu_z(r)|v>, shape (n_v, n_v)
    """

    monomer: Monomer
    blocks: tuple[ElectricBlock, ...]
    energy_zero: float
    electric_strength: float | None = None
    response_table: ElectricResponseTable | ElectronicElectricResponseTable | None = None
    dipole_integrals: NDArray[np.float64] | None = None
    _axial: Axial | None = field(default=None, repr=False, compare=False)
    _induced: tuple[tuple[int, int, NDArray[np.float64]], ...] = field(default=(), repr=False)
    _block_map: dict[int, ElectricBlock] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.monomer, Monomer):
            raise TypeError("Electric requires a Monomer")
        if not isfinite(self.energy_zero):
            raise ValueError("energy_zero must be finite")
        if self.electric_strength is None:
            if not self.is_atom:
                raise ValueError("Diatomic electric states require a field strength")
        elif not isfinite(self.electric_strength):
            raise ValueError("electric_strength must be finite")
        if self.is_atom:
            if self.dipole_integrals is not None or self.response_table is not None or self._induced:
                raise ValueError("Fixed-parity atoms do not take a diatomic electric response")
        elif self.dipole_integrals is None:
            raise ValueError("Diatomic electric states require dipole integrals")
        else:
            object.__setattr__(self, "dipole_integrals", _readonly_array(self.dipole_integrals))
        block_map = {block.two_m: block for block in self.blocks}
        if len(block_map) != len(self.blocks):
            raise ValueError("Electric blocks must have unique two_m values")
        if any((block._coefficients is None) != self.is_identity_expansion for block in self.blocks):
            raise ValueError("Only fixed-parity atom blocks may omit the expansion matrix")
        object.__setattr__(self, "_block_map", block_map)

    @property
    def is_atom(self) -> bool:
        """Return whether the field-free monomer is an atom."""
        return self.monomer.is_atom

    @property
    def is_diatom(self) -> bool:
        """Return whether the field-free monomer is a diatom."""
        return self.monomer.is_diatom

    @property
    def is_identity_expansion(self) -> bool:
        """Only unperturbed atomic levels use the implicit identity."""
        return self.is_atom and self._axial is None

    @property
    def two_m_values(self) -> tuple[int, ...]:
        """Return the available doubled SF projections in ascending order."""
        return tuple(block.two_m for block in self.blocks)

    @property
    def two_j_max(self) -> int:
        """Return the largest doubled field-free angular momentum j."""
        if self.is_atom:
            return max(self.monomer.fs.two_j_levels)
        return max(prim.fs_state.two_j for block in self.monomer.blocks for prim in block.primitive_states)

    @property
    def m_values(self) -> tuple[float, ...]:
        """Return all retained signed projections."""
        return tuple(b.m for b in self.blocks)

    def block(self, m: float) -> ElectricBlock:
        """Return one fixed-m electric block."""
        key = doubled(m, "m", signed=True)
        try:
            return self._block_map[key]
        except KeyError:
            raise KeyError(f"Unavailable m={m}. Available projections: {self.m_values}") from None

    def relative_energies(self, m: float) -> NDArray[np.float64]:
        """Get one block's dressed energies relative to energy_zero."""
        return self.block(m).relative_energies

    def stark_matrix(self, m: float) -> NDArray[np.float64]:
        """Return the full Stark matrix in the field-free level basis, in Hartree."""
        block = self.block(m)
        result = np.zeros((len(block.levels), len(block.levels)))
        if self._axial is not None:
            result += self._axial.matrix(block.levels, block.two_m, self.electric_strength)
        if self.dipole_integrals is None:
            return result
        for rank, abs_q, radial in ((1, 0, self.dipole_integrals), *self._induced):
            index, reduced = _reduced_matrix(self.monomer, radial, rank, abs_q)
            result += _matrix_for_two_m(self.monomer, block.levels, index, reduced, block.two_m, rank)
        return result


# ----------------------------------------------------------------------------------------
def available_two_m_values(monomer: Monomer) -> tuple[int, ...]:
    """Return every doubled SF projection admitted by the field-free levels.

    Inputs:
        monomer: Monomer - atomic or diatomic fine-structure monomer

    Returns:
        two_m_values: tuple[int, ...] - allowed doubled projections in
            ascending order
    """
    if not isinstance(monomer, Monomer):
        raise TypeError("available_two_m_values requires a Monomer")
    two_f_set = {block.two_f for block in monomer.blocks}
    return tuple(sorted({two_m for two_f in two_f_set for two_m in range(-two_f, two_f + 1, 2)}))


# ----------------------------------------------------------------------------------------
def _reduced_matrix(
    monomer: Monomer,
    radial: NDArray[np.float64],
    rank: int,
    abs_q: int,
) -> tuple[dict[SpinLevelRef, int], NDArray[np.float64]]:
    r"""Recouple a rovibronic tensor to the field-free hyperfine eigenbasis.

    Formula:
        <(j' I') f'||T^k||(j I) f> = delta(I',I) (-1)^(j'+I+f+k)
        sqrt((2f'+1)(2f+1)) {j' f' I; f j k} <j'||T^k||j>.
        Braces denote a Wigner 6-j symbol. For I=0, f=j and the factor is unity.
        The outer block prefactor supplies the f multiplicities in either case.
    """
    level_index: dict[SpinLevelRef, int] = {}
    block_slices: list[slice] = []
    pos = 0
    for block_idx, block in enumerate(monomer.blocks):
        size = int(block.energies.size)
        for tau in range(size):
            level_index[SpinLevelRef(block_idx, tau)] = pos + tau
        block_slices.append(slice(pos, pos + size))
        pos += size

    reduced = np.zeros((pos, pos), dtype=np.float64)
    if pos == 0 or not np.any(radial != 0.0):
        reduced.setflags(write=False)
        return level_index, reduced

    # A coupled f block can contain several j and I values for the same electronic state.
    primitives = []
    for block in monomer.blocks:
        groups = {}
        for prim, coeff in zip(block.primitive_states, block.primitive_coefficients, strict=True):
            state = prim.fs_state
            key = (state.two_lambda, state.two_sigma, prim.two_I)
            groups.setdefault(key, []).append((state.two_j, coeff))
        primitives.append(groups)

    for bi, b_bra in enumerate(monomer.blocks):
        eb = primitives[bi]
        sb = block_slices[bi]
        for bj in range(bi, len(monomer.blocks)):
            b_ket = monomer.blocks[bj]
            if b_bra.parity * b_ket.parity != (-1) ** rank:
                continue
            if abs(b_bra.two_f - b_ket.two_f) > 2 * rank or b_bra.two_f + b_ket.two_f < 2 * rank:
                continue
            ek = primitives[bj]
            prefactor = sqrt((b_bra.two_f + 1) * (b_ket.two_f + 1))
            acc = np.zeros((b_bra.energies.size, b_ket.energies.size), dtype=np.float64)
            for (lam, sigma, two_I), rows in eb.items():
                two_q = 2 * lam if abs_q else 0
                omega = lam + sigma
                partners = ek.get((lam - two_q, sigma, two_I), ())
                for jp, bra in rows:
                    for j, ket in partners:
                        ang = (-1.0) ** ((jp - omega) // 2) * w3(jp, 2 * rank, j, -omega, two_q, omega - two_q)
                        if not ang:
                            continue
                        if two_I:
                            ang *= (
                                (-1.0) ** ((jp + two_I + b_ket.two_f) // 2 + rank)
                                * sqrt((jp + 1) * (j + 1))
                                * w6(jp, b_bra.two_f, two_I, b_ket.two_f, j, 2 * rank)
                            )
                        rad = radial[b_bra.v, b_ket.v] if radial.ndim == 2 else radial[b_bra.v, jp // 2, b_ket.v, j // 2]
                        acc += rad * ang * np.outer(bra, ket)
            block_val = prefactor * acc
            sk = block_slices[bj]
            reduced[sb, sk] = block_val
            if bj != bi:
                # <j || T^(k) || j'> = (-1)^(j - j') <j' || T^(k) || j>
                reduced[sk, sb] = ((-1.0) ** ((b_ket.two_f - b_bra.two_f) // 2)) * block_val.T

    reduced.setflags(write=False)
    return level_index, reduced


# ----------------------------------------------------------------------------------------
def _matrix_for_two_m(
    monomer: Monomer,
    levels: tuple[SpinLevelRef, ...],
    level_index: dict[SpinLevelRef, int],
    reduced: NDArray[np.float64],
    two_m: int,
    rank: int,
) -> NDArray[np.float64]:
    """Assemble the symmetric rank-k matrix for one fixed two_m."""
    size = len(levels)
    if size == 0 or not np.any(reduced != 0.0):
        return np.zeros((size, size), dtype=np.float64)

    selected = np.fromiter((level_index[level] for level in levels), dtype=np.intp, count=size)
    sub = reduced[np.ix_(selected, selected)]
    two_fs = [monomer.blocks[level.block].two_f for level in levels]

    # Evaluate the Wigner 3-j factor once per distinct (two_j', two_j) pair.
    unique_f = sorted(set(two_fs))
    f_to_pos = {two_f: idx for idx, two_f in enumerate(unique_f)}
    n_f = len(unique_f)
    w_table = np.zeros((n_f, n_f), dtype=np.float64)
    for i, jp in enumerate(unique_f):
        phase = (-1.0) ** ((jp - two_m) // 2)
        for j_idx, j in enumerate(unique_f):
            if abs(jp - j) <= 2 * rank and jp + j >= 2 * rank:
                w_table[i, j_idx] = phase * w3(jp, 2 * rank, j, -two_m, 0, two_m)

    f_idx = np.fromiter((f_to_pos[two_f] for two_f in two_fs), dtype=np.intp, count=size)
    matrix = w_table[np.ix_(f_idx, f_idx)] * sub
    return 0.5 * (matrix + matrix.T)


# ----------------------------------------------------------------------------------------
def _resolve_response_table(
    response: ElectricResponseTable | ElectronicElectricResponseTable | str | Path | None,
) -> ElectricResponseTable | ElectronicElectricResponseTable | None:
    if response is None:
        return None
    if isinstance(response, str | Path):
        return load_response_csv(response)
    if isinstance(response, ElectricResponseTable | ElectronicElectricResponseTable):
        return response
    message = "response must be an ElectricResponseTable, ElectronicElectricResponseTable, a CSV path, or None"
    logger.error(message)
    raise TypeError(message)


def prepare_dipole_integrals(
    monomer: Monomer,
    response: ElectricResponseTable | ElectronicElectricResponseTable | str | Path | None,
) -> NDArray[np.float64]:
    """Return field-independent vibrational permanent-dipole matrix with axes (v', v) or (v', j', v, j) for numerical rotation."""
    if not isinstance(monomer, Monomer) or not monomer.is_diatom:
        raise TypeError("prepare_dipole_integrals requires a diatomic Monomer")
    return _radial_terms(monomer, _resolve_response_table(response), dipole_only=True)[1, 1, 0]


def _radial_terms(monomer, table, *, dipole_only=False):
    """Return PODVR integrals by (field power, tensor rank, |q|), omitting the overall minus sign."""
    rv = monomer.fs.rovib
    waves = monomer.vib.wavefunctions if rv is None else rv.WF_vj
    axes = waves.shape[1:]
    if table is None:
        return {(1, 1, 0): np.zeros(axes + axes)}
    waves = waves.reshape(waves.shape[0], -1)
    values = table.evaluate(monomer.vib.grids)
    components = list(values.values()) if isinstance(values, dict) else [values]
    mu = components[0].mu_z
    if any(not np.allclose(mu, item.mu_z, rtol=1e-12, atol=1e-15) for item in components[1:]):
        raise ValueError("All electronic response components must share the same mu_z")

    def axial(name):
        arrays = [getattr(item, name) for item in components]
        if all(array is None for array in arrays):
            return 0.0
        if any(array is None for array in arrays):
            raise ValueError(f"Inconsistent electronic response columns for {name}")
        return np.mean(arrays, axis=0) if len(arrays) > 1 else arrays[0]

    terms = {(1, 1, 0): mu}
    if not dipole_only:
        xx, zz = axial("alpha_xx"), axial("alpha_zz")
        zzz, xxz = axial("beta_zzz"), axial("beta_xxz")
        if np.any(xx) or np.any(zz):
            terms[2, 0, 0] = (2 * xx + zz) / 6
            terms[2, 2, 0] = (zz - xx) / 3
        if np.any(zzz) or np.any(xxz):
            terms[3, 1, 0] = (zzz + 2 * xxz) / 10
            terms[3, 3, 0] = (zzz - 3 * xxz) / 15
        for power, name, factor in ((2, "alpha_xx_off", sqrt(2 / 3)), (3, "beta_xxz_off", sqrt(2 / 15))):
            off = getattr(components[0], name)
            for other in components[1:]:
                partner = getattr(other, name)
                if (partner is None) != (off is None) or (off is not None and not np.allclose(off, partner, rtol=1e-12, atol=1e-15)):
                    raise ValueError(f"All electronic response components must share the same {name}")
            if off is not None and np.any(off):
                if monomer.two_lambda_abs != 2:
                    raise ValueError(f"{name} requires a Pi monomer (two_lambda_abs=2)")
                terms[power, power, 2] = factor * off
    integrals = {}
    for key, curve in terms.items():
        if key != (1, 1, 0) and not np.any(curve):
            continue
        matrix = np.einsum("gv,g,gw->vw", waves, curve, waves, optimize=True)
        integrals[key] = (0.5 * (matrix + matrix.T)).reshape(axes + axes)
    return integrals


@dataclass(frozen=True)
class PreparedDipoleOperator:
    """Field-independent Stark coefficients for multi-field solves.

    Members:
        monomer: field-free diatom
        response_table: input curves in atomic units
        radial: vibrational matrices indexed by (field power, tensor rank, |q|)
        common_reference: lowest block reference in Hartree
        levels_by_two_m: ordered field-free levels by absolute doubled projection
        energies_by_two_m: corresponding energies relative to common_reference
        coefficients_by_two_m: matrices multiplying -E**power for each projection
    """

    monomer: Monomer = field(repr=False)
    response_table: ElectricResponseTable | ElectronicElectricResponseTable | None
    radial: dict[tuple[int, int, int], NDArray[np.float64]]
    common_reference: float
    levels_by_two_m: dict[int, tuple[SpinLevelRef, ...]]
    energies_by_two_m: dict[int, NDArray[np.float64]]
    coefficients_by_two_m: dict[int, dict[int, NDArray[np.float64]]]

    @property
    def unit_dipoles(self) -> NDArray[np.float64]:
        """Return permanent dipole integrals in atomic units."""
        return self.radial[1, 1, 0]


def prepare_dipole_operator(
    monomer: Monomer,
    response: ElectricResponseTable | ElectronicElectricResponseTable | str | Path | None,
) -> PreparedDipoleOperator:
    """Precompute Stark matrices through cubic field order for all projections."""
    if not isinstance(monomer, Monomer) or not monomer.is_diatom:
        raise TypeError("prepare_dipole_operator requires a diatomic Monomer")
    table = _resolve_response_table(response)
    return _prepare_operator(monomer, table, _radial_terms(monomer, table), available_two_m_values(monomer))


def _prepare_operator(monomer, response_table, radial, projections):
    reduced_terms = {}
    for (power, rank, abs_q), matrix in radial.items():
        matrix.setflags(write=False)
        if np.any(matrix):
            index, reduced = _reduced_matrix(monomer, matrix, rank, abs_q)
            if (power, rank) in reduced_terms:
                reduced = reduced_terms[power, rank][1] + reduced
            reduced_terms[power, rank] = index, reduced
    common_reference = min(block.reference_energy for block in monomer.blocks)
    available_nonneg = tuple(sorted({abs(two_m) for two_m in projections}))

    levels_by_two_m: dict[int, tuple[SpinLevelRef, ...]] = {}
    energies_by_two_m: dict[int, NDArray[np.float64]] = {}
    coefficients = {}
    for abs_two_m in available_nonneg:
        selected = [
            (float(block.reference_energy - common_reference) + float(relative), SpinLevelRef(block_idx, tau))
            for block_idx, block in enumerate(monomer.blocks)
            if abs_two_m <= block.two_f and (block.two_f - abs_two_m) % 2 == 0
            for tau, relative in enumerate(block.relative_energies)
        ]
        selected.sort(key=lambda entry: (entry[0], entry[1].block, entry[1].tau))
        levels = tuple(entry[1] for entry in selected)
        energies = np.asarray([entry[0] for entry in selected], dtype=np.float64)
        energies.setflags(write=False)
        by_power = {}
        for (power, rank), (index, reduced) in reduced_terms.items():
            term = _matrix_for_two_m(monomer, levels, index, reduced, abs_two_m, rank)
            if power in by_power:
                by_power[power] += term
            elif np.any(term):
                by_power[power] = term
        for term in by_power.values():
            term.setflags(write=False)
        coefficients[abs_two_m] = by_power
        levels_by_two_m[abs_two_m] = levels
        energies_by_two_m[abs_two_m] = energies

    return PreparedDipoleOperator(
        monomer=monomer,
        response_table=response_table,
        radial=radial,
        common_reference=common_reference,
        levels_by_two_m=levels_by_two_m,
        energies_by_two_m=energies_by_two_m,
        coefficients_by_two_m=coefficients,
    )


def build_diatom_electric(
    monomer: Monomer,
    response: ElectricResponseTable | ElectronicElectricResponseTable | str | Path | None = None,
    *,
    electric_strength: float,
    electric_strength_unit: ElectricFieldUnit = "au",
    two_m_values: Sequence[int] | None = None,
    energy_zero: float | None = None,
    unit_dipoles: NDArray[np.float64] | None = None,
    dipole_operator: PreparedDipoleOperator | None = None,
    axial: Axial | None = None,
) -> Electric:
    r"""
    Build electric-field-dressed fine-structure blocks for one diatom.

    Formula:
        With x = cos(theta_SF) and signed static field E in atomic units,

        H_S = -E mu_z x - E^2 [alpha_xx (1-x^2) + alpha_zz x^2]/2
              - E^3 [beta_zzz x^3 + 3 beta_xxz x (1-x^2)]/6.

        This is the diagonal part, averaged over signed Lambda partners.
        For Pi, the real off-diagonal Cartesian entries in the xz plane give
        H_{+,-} = -(1-x^2)(E^2 alpha_xx_off + E^3 x beta_xxz_off)/2.
        D^2_{0,±2} = sqrt(3/8)(1-x^2), D^3_{0,±2} = sqrt(15/8)x(1-x^2)
        in this plane. Missing components contribute zero.

        For every requested two_m, all field-free levels with |m| <= f and
        matching projection parity are retained (f=j without nuclear spin). Because the fixed-m
        Hamiltonian satisfies the exact xz-mirror relation

        H^(-m) = D H^(+m) D,    D_L = epsilon_L (-1)^(f_L - |m|),

        only non-negative |two_m| blocks are diagonalized; negative two_m
        blocks reuse the same eigenvalues and mirror-signed eigenvectors.

        Diagonalize relative to the lowest field-free block reference
        energy, independently of the input monomer energy zero. Compute
        relative thresholds from these eigenvalues before adding back the
        absolute reference for output. When ``energy_zero`` is None, the
        reported zero is the lowest dressed energy across all available
        projections.

    Inputs:
        monomer: Monomer - field-free diatomic fine-structure basis
            with optional nuclear spin
        response: ElectricResponseTable | ElectronicElectricResponseTable |
            str | Path | None - response table, state-resolved table,
            scalar/resolved CSV path, or None for a zero response
        axial: additional fixed-m interactions in Hartree
        electric_strength: float - signed electric field in the selected unit
        electric_strength_unit: ElectricFieldUnit - input unit, au or kV/cm
        two_m_values: Sequence[int] | None - doubled SF projections to build;
            None builds every projection admitted by the field-free levels
        energy_zero: float | None - common absolute energy zero; None uses the
            lowest field-dressed monomer eigenenergy
        unit_dipoles: NDArray | None - field-independent matrix
            <v'|mu_z(r)|v>, axes (v', v) or (v', j', v, j) for numerical rotation, as an alternative to response
        dipole_operator: PreparedDipoleOperator | None - precomputed fixed-m
            matrices for the same monomer, as an alternative to the other dipole inputs

    Returns:
        basis: Electric - dressed blocks grouped by two_m
    """
    if not isinstance(monomer, Monomer) or not monomer.is_diatom:
        message = "Fine-structure electric monomer construction requires a diatomic Monomer"
        logger.error(message)
        raise TypeError(message)
    strength = electric_field_to_au(electric_strength, electric_strength_unit)

    if sum(value is not None for value in (response, unit_dipoles, dipole_operator)) > 1:
        raise ValueError("Specify at most one of response, unit_dipoles, and dipole_operator")
    if dipole_operator is not None:
        if dipole_operator.monomer is not monomer:
            raise ValueError("dipole_operator must belong to the same Monomer object")
        response_table = dipole_operator.response_table
    else:
        response_table = _resolve_response_table(response)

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

    rv = monomer.fs.rovib
    axes = (monomer.vib.wavefunctions.shape[1],) if rv is None else rv.E_vj.shape
    if dipole_operator is None:
        if unit_dipoles is not None:
            unit_arr = np.asarray(unit_dipoles, dtype=np.float64)
            if unit_arr.shape != axes + axes or not np.all(np.isfinite(unit_arr)):
                message = f"unit_dipoles must be a finite array with shape {axes + axes}, but got {unit_arr.shape}"
                logger.error(message)
                raise ValueError(message)
            radial = {(1, 1, 0): 0.5 * (unit_arr + np.moveaxis(unit_arr, tuple(range(len(axes))), tuple(range(len(axes), 2 * len(axes)))))}
        else:
            radial = _radial_terms(monomer, response_table if strength else None)
        dipole_operator = _prepare_operator(monomer, response_table, radial, available if energy_zero is None else requested)
    dipole_integrals = -strength * dipole_operator.unit_dipoles
    common_reference = dipole_operator.common_reference

    # Cache solved non-negative |two_m| blocks: (levels, eigenvalues_relative, eigenvectors_pos)
    solved_pos: dict[int, tuple[tuple[SpinLevelRef, ...], NDArray[np.float64], NDArray[np.float64]]] = {}

    def solve_nonneg(abs_two_m: int) -> tuple[tuple[SpinLevelRef, ...], NDArray[np.float64], NDArray[np.float64]]:
        if abs_two_m in solved_pos:
            return solved_pos[abs_two_m]
        levels = dipole_operator.levels_by_two_m[abs_two_m]
        level_energies = dipole_operator.energies_by_two_m[abs_two_m]
        coefficients = dipole_operator.coefficients_by_two_m[abs_two_m]
        if not strength or (not coefficients and axial is None):
            eigenvalues = level_energies.copy()
            eigenvectors = np.eye(len(levels), dtype=np.float64)
        else:
            hamiltonian = sum((-(strength**power) * matrix for power, matrix in coefficients.items()), start=np.zeros((len(levels), len(levels))))
            if axial is not None:
                hamiltonian += axial.matrix(levels, abs_two_m, strength)
            hamiltonian[np.diag_indices(len(levels))] += level_energies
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

    blocks: list[ElectricBlock] = []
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
            ElectricBlock(
                two_m=two_m,
                levels=levels,
                energies=common_reference + eigenvalues,
                relative_energies=eigenvalues - zero_relative,
                _coefficients=eigenvectors,
            )
        )

    logger.debug(
        "Prepared {} field-dressed fine-structure blocks ({} dressed states) at electric_strength={:.6g} a.u.",
        len(blocks),
        sum(block.n_state for block in blocks),
        strength,
    )
    return Electric(
        monomer=monomer,
        blocks=tuple(blocks),
        energy_zero=zero,
        electric_strength=strength,
        response_table=response_table,
        dipole_integrals=dipole_integrals,
        _axial=axial,
        _induced=tuple(
            (rank, abs_q, _readonly_array(-(strength**power) * matrix))
            for (power, rank, abs_q), matrix in dipole_operator.radial.items()
            if power > 1 and strength
        ),
    )


# ----------------------------------------------------------------------------------------
def available_atom_two_m_values(monomer: Monomer) -> tuple[int, ...]:
    """Return every doubled projection admitted by the field-free atom levels."""
    if not isinstance(monomer, Monomer) or monomer.kind != "atom":
        raise TypeError("available_atom_two_m_values requires an atomic Monomer")
    return available_two_m_values(monomer)


def build_atom_electric(
    monomer: Monomer,
    *,
    two_m_values: Sequence[int] | None = None,
    energy_zero: float | None = None,
    electric_strength: float | None = None,
    axial: Axial | None = None,
) -> Electric:
    r"""
    Build fixed-two_m atom blocks with optional axial tensor interactions.

    The electric field does not couple states inside one fixed-parity atomic
    LS term through a permanent dipole. With custom terms the matrix
    H_ab(m) = E_a delta_ab + axial_ab(m) is diagonalized in each block.

    Inputs:
        monomer: Monomer - field-free atomic fine-structure basis
            with optional nuclear spin
        two_m_values: Sequence[int] | None - doubled projections to build;
            None builds every projection admitted by the field-free levels
        energy_zero: float | None - atom energy zero; None keeps monomer.energy_zero
        axial: additional fixed-m interactions in Hartree
        electric_strength: float | None - signed field in atomic units or None to reuse the same atom at every field

    Returns:
        basis: Electric - atom blocks grouped by two_m
    """
    if not isinstance(monomer, Monomer) or monomer.kind != "atom":
        raise TypeError("build_atom_electric requires an atomic Monomer")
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

    blocks: list[ElectricBlock] = []
    for two_m in requested:
        selected: list[tuple[float, SpinLevelRef]] = []
        for block_idx, block in enumerate(monomer.blocks):
            if abs(two_m) > block.two_f or (block.two_f - two_m) % 2:
                continue
            offset = float(block.reference_energy - common_reference)
            for tau, relative in enumerate(block.relative_energies):
                selected.append((offset + float(relative), SpinLevelRef(block_idx, tau)))
        if not selected:
            continue
        selected.sort(key=lambda entry: (entry[0], entry[1].block, entry[1].tau))
        levels = tuple(entry[1] for entry in selected)
        level_energies = np.asarray([entry[0] for entry in selected], dtype=np.float64)
        vectors = None
        if axial is not None:
            if electric_strength is None:
                raise ValueError("Custom atomic Stark terms require an electric strength")
            matrix = axial.matrix(levels, abs(two_m), electric_strength)
            level_energies, vectors = np.linalg.eigh(np.diag(level_energies) + matrix)
            vectors = phase_fix(vectors)
            if two_m < 0:
                signs = [monomer.blocks[lvl.block].parity * (-1) ** ((monomer.blocks[lvl.block].two_f - abs(two_m)) // 2) for lvl in levels]
                vectors = np.asarray(signs)[:, None] * vectors
        atom_energies = common_reference + level_energies
        blocks.append(
            ElectricBlock(
                two_m=two_m,
                levels=levels,
                energies=atom_energies,
                _coefficients=vectors,
                relative_energies=level_energies - zero_relative,
            )
        )
    if not blocks:
        raise ValueError("No atom blocks survived the projection selection")
    return Electric(monomer=monomer, blocks=tuple(blocks), energy_zero=zero, electric_strength=electric_strength, _axial=axial)
