"""Diatomic fine-structure and hyperfine-structure bases, constants, and operators."""

import csv
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, fields
from functools import cache
from math import isfinite, sqrt
from pathlib import Path
from typing import TYPE_CHECKING, Literal, cast

import numpy as np
from numpy.typing import NDArray

from pyticc.basis.dvr import build_sine_dvr
from pyticc.basis.podvr import VibPODVR, build_VibPODVR
from pyticc.basis.rovib import RovibBasis
from pyticc.constants import ENERGY_TO_AU, EnergyUnit, energy_to_au
from pyticc.quantum import doubled
from pyticc.spin.nuclear import w3

if TYPE_CHECKING:
    from pyticc.tensor import TensorTerm

FS_CONSTANT_COLUMNS = ("v", "constant", "value", "unit")
FS_CONSTANT_NAMES = ("A", "B", "D", "H", "gamma", "lambda_ss", "O", "P", "Q", "M", "N")

SITE_CONSTANT_NAMES = (
    "orbital",
    "fermi",
    "spin_dipole",
    "spin_dipole_offdiag",
    "spin_rotation",
    "quadrupole",
    "quadrupole_offdiag",
)
PAIR_CONSTANT_NAMES = ("spin_spin_scalar", "spin_spin_dipole")
HFS_CONSTANT_COLUMNS = ("v", "nucleus", "constant", "value", "unit")

RovibronicTensor = Literal["orbital", "spin", "spin_dipole", "spin_dipole_offdiag", "rotation", "axis", "quadrupole_offdiag"]


# ========================================================================================
# Signed Hund-case-(a) primitive states
# ========================================================================================
@dataclass(frozen=True, order=True)
class FSState:
    """One signed Hund-case-(a) primitive molecular state |v j Omega Lambda S Sigma>."""

    v: int
    two_j: int
    two_omega: int
    two_lambda: int
    two_S: int
    two_sigma: int

    def __post_init__(self) -> None:
        if self.two_lambda % 2:
            raise ValueError(f"Lambda must be integral, but two_lambda={self.two_lambda}")
        if abs(self.two_sigma) > self.two_S or (self.two_S - self.two_sigma) % 2:
            raise ValueError(f"Sigma={self.two_sigma}/2 is incompatible with S={self.two_S}/2")
        if self.two_omega != self.two_lambda + self.two_sigma:
            raise ValueError("Hund-case-(a) state requires Omega = Lambda + Sigma")
        if abs(self.two_omega) > self.two_j or (self.two_j - self.two_omega) % 2:
            raise ValueError(f"Omega={self.two_omega}/2 is incompatible with j={self.two_j}/2")

    @property
    def j(self) -> float:
        """Return the rotational plus electronic angular momentum in units of hbar."""
        return self.two_j / 2

    @property
    def Omega(self) -> float:
        """Return the projection of j in units of hbar."""
        return self.two_omega / 2

    @property
    def Lambda(self) -> float:
        """Return the signed orbital projection in units of hbar."""
        return self.two_lambda / 2

    @property
    def S(self) -> float:
        """Return the electronic spin in units of hbar."""
        return self.two_S / 2

    @property
    def Sigma(self) -> float:
        """Return the spin projection in units of hbar."""
        return self.two_sigma / 2

    @property
    def partner(self) -> "FSState":
        """Return the signed-projection partner under spatial inversion."""
        return FSState(
            v=self.v,
            two_j=self.two_j,
            two_omega=-self.two_omega,
            two_lambda=-self.two_lambda,
            two_S=self.two_S,
            two_sigma=-self.two_sigma,
        )

    @property
    def is_self_partner(self) -> bool:
        """Return whether inversion leaves every signed projection unchanged."""
        return self == self.partner


@dataclass(frozen=True)
class ParityPair:
    """Canonical primitive pair used to build one parity-adapted state."""

    state: FSState
    partner: FSState
    normalization: float


def parity_pair(state: FSState) -> ParityPair:
    """Return the canonical inversion pair containing state."""
    partner = state.partner
    canonical = min(state, partner)
    canonical_partner = canonical.partner
    normalization = 1.0 if canonical == canonical_partner else 2.0**-0.5
    return ParityPair(canonical, canonical_partner, normalization)


def build_primitive_states(
    v_values: Sequence[int],
    two_j_values: Sequence[int],
    two_lambda_abs: int,
    two_S: int,
) -> tuple[FSState, ...]:
    """Enumerate valid signed Hund-case-(a) primitive states."""
    lambdas = (0,) if two_lambda_abs == 0 else (-two_lambda_abs, two_lambda_abs)

    def states() -> Iterator[FSState]:
        for v in sorted(set(v_values)):
            for two_j in sorted(set(two_j_values)):
                for two_lambda in lambdas:
                    for two_sigma in range(-two_S, two_S + 1, 2):
                        two_omega = two_lambda + two_sigma
                        if abs(two_omega) <= two_j and (two_j - two_omega) % 2 == 0:
                            yield FSState(v, two_j, two_omega, two_lambda, two_S, two_sigma)

    return tuple(states())


# ========================================================================================
# Fine-structure constants and effective Hamiltonian
# ========================================================================================
@dataclass(frozen=True)
class FSConstants:
    """Effective molecular fine-structure constants for one vibrational manifold (Hartree)."""

    A: float = 0.0
    B: float = 0.0
    D: float = 0.0
    H: float = 0.0
    gamma: float = 0.0
    lambda_ss: float = 0.0
    O: float = 0.0  # noqa: E741
    P: float = 0.0
    Q: float = 0.0
    M: float = 0.0
    N: float = 0.0

    @classmethod
    def from_unit(
        cls,
        unit: EnergyUnit,
        *,
        A: float = 0.0,
        B: float = 0.0,
        D: float = 0.0,
        H: float = 0.0,
        gamma: float = 0.0,
        lambda_ss: float = 0.0,
        O: float = 0.0,  # noqa: E741
        P: float = 0.0,
        Q: float = 0.0,
        M: float = 0.0,
        N: float = 0.0,
    ) -> "FSConstants":
        """Construct one constants set from a shared spectroscopic unit."""
        factor = energy_to_au(1.0, unit)
        return cls(
            A=A * factor,
            B=B * factor,
            D=D * factor,
            H=H * factor,
            gamma=gamma * factor,
            lambda_ss=lambda_ss * factor,
            O=O * factor,
            P=P * factor,
            Q=Q * factor,
            M=M * factor,
            N=N * factor,
        )


@dataclass(frozen=True)
class FSConstantsTable:
    """Vibrationally resolved effective molecular constants, stored in Hartree."""

    entries: tuple[tuple[int, FSConstants], ...]

    def __post_init__(self) -> None:
        vibrational_levels = tuple(v for v, _ in self.entries)
        if any(v < 0 for v in vibrational_levels):
            raise ValueError("Fine-structure vibrational quantum numbers must be nonnegative")
        if vibrational_levels != tuple(sorted(set(vibrational_levels))):
            raise ValueError("Fine-structure constant-table entries must have unique, sorted v values")

    @property
    def vibrational_levels(self) -> tuple[int, ...]:
        return tuple(v for v, _ in self.entries)

    def for_v(self, v: int) -> FSConstants:
        for table_v, constants in self.entries:
            if table_v == v:
                return constants
        available = ", ".join(str(value) for value in self.vibrational_levels) or "none"
        raise ValueError(f"No fine-structure constants were supplied for v={v}; available v values: {available}")


def load_fs_constants_csv(path: str | Path) -> FSConstantsTable:
    """Load vibrationally resolved molecular constants from a long-format CSV."""
    csv_path = Path(path).expanduser()
    values_by_v: dict[int, dict[str, float]] = {}
    seen: set[tuple[int, str]] = set()

    with csv_path.open(newline="", encoding="utf-8-sig") as stream:
        data_rows = (line for line in stream if not line.lstrip().startswith("#"))
        reader = csv.DictReader(data_rows)
        columns = tuple(name.strip() for name in reader.fieldnames or ())
        if columns != FS_CONSTANT_COLUMNS:
            expected = ",".join(FS_CONSTANT_COLUMNS)
            raise ValueError(f"Fine-structure constants CSV header must be {expected}, but got {','.join(columns)}")
        for line_number, row in enumerate(reader, start=2):
            try:
                v_text = row["v"].strip()
                v = int(v_text)
                if str(v) != v_text or v < 0:
                    raise ValueError
                name = row["constant"].strip()
                if name not in FS_CONSTANT_NAMES:
                    raise ValueError(f"unknown constant {name!r}; supported constants: {', '.join(FS_CONSTANT_NAMES)}")
                value = float(row["value"])
                if not isfinite(value):
                    raise ValueError("value must be finite")
                unit_text = row["unit"].strip()
                if unit_text not in ENERGY_TO_AU:
                    raise ValueError(f"unknown unit {unit_text!r}; supported units: {', '.join(ENERGY_TO_AU)}")
                key = (v, name)
                if key in seen:
                    raise ValueError(f"duplicate entry for v={v}, constant={name}")
            except (AttributeError, TypeError, ValueError) as error:
                detail = f": {error}" if str(error) else ""
                raise ValueError(f"Invalid fine-structure constant in {csv_path} at line {line_number}{detail}") from error
            seen.add(key)
            values_by_v.setdefault(v, {})[name] = energy_to_au(value, cast(EnergyUnit, unit_text))

    if not values_by_v:
        raise ValueError(f"Fine-structure constants CSV {csv_path} contains no data rows")

    entries = tuple((v, FSConstants(**{name: vals.get(name, 0.0) for name in FS_CONSTANT_NAMES})) for v, vals in sorted(values_by_v.items()))
    return FSConstantsTable(entries)


def _same_block(bra: FSState, ket: FSState) -> bool:
    return bra.v == ket.v and bra.two_j == ket.two_j and bra.two_S == ket.two_S


def _js_off_diagonal(bra: FSState, ket: FSState) -> float:
    if not _same_block(bra, ket) or bra.two_lambda != ket.two_lambda:
        return 0.0
    two_j, two_S = ket.two_j, ket.two_S
    j, S = two_j / 2.0, two_S / 2.0
    factor = sqrt(j * (j + 1.0) * (two_j + 1.0) * S * (S + 1.0) * (two_S + 1.0))
    value = 0.0
    for q in (-1, 1):
        value += w3(two_j, 2, two_j, -bra.two_omega, 2 * q, ket.two_omega) * w3(two_S, 2, two_S, -bra.two_sigma, 2 * q, ket.two_sigma)
    exponent = (two_j - bra.two_omega + two_S - bra.two_sigma) // 2
    return (-1.0) ** exponent * factor * value


def _ladder_factor(order: int, angular: float, projection: float, direction: int) -> float:
    value = 1.0
    for step in range(order):
        if direction == 1:
            value *= (angular - projection - step) * (angular + projection + step + 1.0)
        else:
            value *= (angular + projection - step) * (angular - projection + step + 1.0)
    return sqrt(max(value, 0.0))


def _pi_lambda_doubling(bra: FSState, ket: FSState, constants: FSConstants) -> float:
    if not _same_block(bra, ket) or abs(ket.two_lambda) != 2 or abs(bra.two_lambda) != 2:
        return 0.0
    j, S = ket.two_j / 2.0, ket.two_S / 2.0
    value = 0.0
    for q in (-1, 1):
        if bra.two_lambda != ket.two_lambda - 4 * q:
            continue
        spin_phase = (-1.0) ** ((ket.two_S - bra.two_sigma) // 2)
        if bra.two_omega == ket.two_omega and S >= 1.0:
            spin_rank_two = sqrt((2.0 * S - 1.0) * (2.0 * S) * (2.0 * S + 1.0) * (2.0 * S + 2.0) * (2.0 * S + 3.0))
            value += (
                (constants.O + constants.P + constants.Q)
                * spin_phase
                * spin_rank_two
                * w3(ket.two_S, 4, ket.two_S, -bra.two_sigma, 4 * q, ket.two_sigma)
                / (2.0 * sqrt(6.0))
            )
        rotational_phase = (-1.0) ** ((ket.two_j - bra.two_omega) // 2)
        rotational_prefactor = rotational_phase * sqrt(j * (2.0 * j + 1.0))
        if bra.two_sigma == ket.two_sigma and j >= 1.0:
            value += (
                rotational_prefactor
                * constants.Q
                * sqrt((2.0 * j - 1.0) * (2.0 * j + 2.0) * (2.0 * j + 3.0))
                * w3(ket.two_j, 4, ket.two_j, -bra.two_omega, -4 * q, ket.two_omega)
                / (2.0 * sqrt(3.0))
            )
        if S > 0.0:
            value += (
                rotational_prefactor
                * (constants.P + 2.0 * constants.Q)
                * spin_phase
                * sqrt((j + 1.0) * S * (S + 1.0) * (2.0 * S + 1.0))
                * w3(ket.two_j, 2, ket.two_j, -bra.two_omega, -2 * q, ket.two_omega)
                * w3(ket.two_S, 2, ket.two_S, -bra.two_sigma, 2 * q, ket.two_sigma)
            )
    return value


def _delta_lambda_doubling(bra: FSState, ket: FSState, constants: FSConstants) -> float:
    if not _same_block(bra, ket) or abs(ket.two_lambda) != 4 or abs(bra.two_lambda) != 4:
        return 0.0
    coefficients = (
        constants.Q,
        constants.P + 4.0 * constants.Q,
        constants.O + 3.0 * constants.P + 6.0 * constants.Q,
        constants.N + 2.0 * constants.O + 3.0 * constants.P + 4.0 * constants.Q,
        constants.M + constants.N + constants.O + constants.P + constants.Q,
    )
    j, S = ket.two_j / 2.0, ket.two_S / 2.0
    sigma, omega = ket.two_sigma / 2.0, ket.two_omega / 2.0
    value = 0.0
    for eta in (-1, 1):
        if bra.two_lambda != ket.two_lambda - 8 * eta:
            continue
        for order in range(min(4, ket.two_S) + 1):
            if bra.two_sigma != ket.two_sigma + 2 * order * eta:
                continue
            if bra.two_omega != ket.two_omega - 2 * (4 - order) * eta:
                continue
            value += 0.5 * (-1.0) ** order * coefficients[order] * _ladder_factor(order, S, sigma, eta) * _ladder_factor(4 - order, j, omega, -eta)
    return value


def effective_hamiltonian(
    states: tuple[FSState, ...], constants: FSConstants, vibrational_energy: float = 0.0, *, fs_terms: Sequence["TensorTerm"] = ()
) -> NDArray[np.float64]:
    """Construct the signed-projection effective molecular fine-structure Hamiltonian."""
    size = len(states)
    matrix = np.empty((size, size), dtype=np.float64)
    n_squared = np.empty((size, size), dtype=np.float64)
    for row, bra in enumerate(states):
        for column, ket in enumerate(states):
            js_off = _js_off_diagonal(bra, ket)
            rot = -2.0 * js_off
            smr = constants.gamma * js_off
            so = 0.0
            ss = 0.0
            if bra == ket:
                j, S = ket.two_j / 2.0, ket.two_S / 2.0
                omega, sigma = ket.two_omega / 2.0, ket.two_sigma / 2.0
                rot += j * (j + 1.0) + S * (S + 1.0) - 2.0 * omega * sigma
                smr += constants.gamma * (omega * sigma - S * (S + 1.0))
                so = constants.A * bra.two_lambda * bra.two_sigma / 4.0
                ss = 2.0 * constants.lambda_ss * (3.0 * sigma**2 - S * (S + 1.0)) / 3.0
            ld = (
                _pi_lambda_doubling(bra, ket, constants)
                if abs(ket.two_lambda) == 2
                else (_delta_lambda_doubling(bra, ket, constants) if abs(ket.two_lambda) == 4 else 0.0)
            )
            n_squared[row, column] = rot
            matrix[row, column] = so + smr + ss + ld + (vibrational_energy if row == column else 0.0)
    n_squared = 0.5 * (n_squared + n_squared.T)
    matrix += constants.B * n_squared
    if constants.D != 0.0 or constants.H != 0.0:
        n_fourth = n_squared @ n_squared
        matrix -= constants.D * n_fourth
        if constants.H != 0.0:
            matrix += constants.H * (n_fourth @ n_squared)
    if fs_terms:
        from pyticc.tensor import signed_block

        block = signed_block(states)
        for term in fs_terms:
            if term.operator.basis != "hund_a":
                raise ValueError("fs_terms require hund_a operators")
            matrix += term.value(v=states[0].v) * term.operator.matrix(block)
    return 0.5 * (matrix + matrix.T)


@dataclass(frozen=True)
class FSLevelBlock:
    """Fine-structure eigenlevels for one fixed (v, j, parity) diatomic block."""

    v: int
    two_j: int
    parity: int
    primitive_states: tuple[FSState, ...]
    transform: NDArray[np.float64]
    energies: NDArray[np.float64]
    coefficients: NDArray[np.float64]

    @property
    def j(self) -> float:
        """Return the fine-structure angular momentum in units of hbar."""
        return self.two_j / 2


def parity_transform(states: tuple[FSState, ...], parity: int, *, reflection_parity: int = 1) -> NDArray[np.float64]:
    """Construct the signed primitive-to-monomer-parity transformation."""
    index = {state: position for position, state in enumerate(states)}
    if len(index) != len(states) or any(state.partner not in index for state in states):
        raise ValueError("Primitive fine-structure basis must contain each inversion partner exactly once")
    columns: list[NDArray[np.float64]] = []
    consumed: set[FSState] = set()
    for state in states:
        if state in consumed:
            continue
        partner = state.partner
        consumed.update((state, partner))
        exponent = (state.two_j - state.two_S) // 2
        q = int((-1) ** exponent)
        if state.two_lambda == 0:
            q *= reflection_parity
        column = np.zeros(len(states), dtype=np.float64)
        if state == partner:
            if parity * q == 1:
                column[index[state]] = 1.0
                columns.append(column)
            continue
        representative = state if (state.two_lambda, state.two_sigma, state.two_omega) > (0, 0, 0) else partner
        representative_partner = representative.partner
        column[index[representative]] = 2.0**-0.5
        column[index[representative_partner]] = parity * q * 2.0**-0.5
        columns.append(column)
    return np.column_stack(columns) if columns else np.empty((len(states), 0), dtype=np.float64)


def diagonalize_block(
    states: tuple[FSState, ...],
    constants: FSConstants,
    parity: int,
    *,
    vibrational_energy: float = 0.0,
    reflection_parity: int = 1,
    fs_terms: Sequence["TensorTerm"] = (),
) -> FSLevelBlock:
    """Diagonalize one fixed-(v, j, parity) effective molecular Hamiltonian."""
    if not states:
        raise ValueError("Fine-structure block requires at least one primitive state")
    labels = {(state.v, state.two_j, state.two_S) for state in states}
    if len(labels) != 1:
        raise ValueError("Fine-structure diagonalization requires one fixed (v, j, S) block")
    transform = parity_transform(states, parity, reflection_parity=reflection_parity)
    signed = effective_hamiltonian(states, constants, vibrational_energy, fs_terms=fs_terms)
    parity_matrix = transform.T @ signed @ transform
    energies, coefficients = np.linalg.eigh(parity_matrix)
    v, two_j, _ = next(iter(labels))
    return FSLevelBlock(v, two_j, parity, states, transform, energies, coefficients)


@dataclass(frozen=True)
class DiatomFSBasis:
    """Vibrational and fine-structure eigenbasis of one open-shell diatom."""

    vib: VibPODVR
    blocks: tuple[FSLevelBlock, ...]
    energy_zero: float
    two_lambda_abs: int
    two_S: int
    rovib: RovibBasis | None = None

    @property
    def Lambda(self) -> float:
        """Return the absolute orbital projection in units of hbar."""
        return self.two_lambda_abs / 2

    @property
    def S(self) -> float:
        """Return the electronic spin in units of hbar."""
        return self.two_S / 2

    def radial(self, v: int, j: float) -> NDArray[np.float64]:
        """Return the normalized radial wave function for physical (v, j)."""
        key = doubled(j, "j")
        if not any(b.v == v and b.two_j == key for b in self.blocks):
            raise KeyError(f"Unavailable state v={v}, j={j}")
        return self.radial_two_j(v, key)

    def radial_two_j(self, v: int, two_j: int) -> NDArray[np.float64]:
        """Return the normalized PODVR column for one primitive state."""
        if self.rovib is None:
            return self.vib.wavefunctions[:, v]
        return self.rovib.WF_vj[:, v, two_j // 2]


def build_diatom_fs_basis(
    vib: VibPODVR,
    two_j_values: Sequence[int],
    two_lambda_abs: int,
    two_S: int,
    constants: Sequence[FSConstants] | FSConstants | FSConstantsTable | str | Path,
    *,
    vmin: int = 0,
    reflection_parity: int = 1,
    fs_terms: Sequence["TensorTerm"] = (),
    energy_zero: float | None = None,
) -> DiatomFSBasis:
    """Diagonalize every retained vibrational, rotational, and parity block."""
    if not isinstance(vmin, int) or isinstance(vmin, bool) or vmin < 0 or vmin >= vib.energies.size:
        raise ValueError(f"vmin must satisfy 0 <= vmin < {vib.energies.size}, got {vmin}")
    retained_v = range(vmin, vib.energies.size)
    table = load_fs_constants_csv(constants) if isinstance(constants, str | Path) else constants
    if isinstance(table, FSConstantsTable):
        per_v = {v: table.for_v(v) for v in retained_v}
    elif isinstance(table, FSConstants):
        per_v = {v: table for v in retained_v}
    else:
        seq = tuple(table)
        if len(seq) == vib.energies.size:
            per_v = {v: seq[v] for v in retained_v}
        elif len(seq) == len(retained_v):
            per_v = {v: seq[i] for i, v in enumerate(retained_v)}
        else:
            raise ValueError(f"Expected {len(retained_v)} (or {vib.energies.size}) fine-structure constant sets, but got {len(seq)}")
    blocks: list[FSLevelBlock] = []
    for v in retained_v:
        vibrational_energy = vib.energies[v]
        for two_j in sorted(set(two_j_values)):
            states = build_primitive_states((v,), (two_j,), two_lambda_abs, two_S)
            if not states:
                continue
            for parity in (-1, 1):
                block = diagonalize_block(
                    states,
                    per_v[v],
                    parity,
                    vibrational_energy=float(vibrational_energy),
                    reflection_parity=reflection_parity,
                    fs_terms=fs_terms,
                )
                if block.energies.size:
                    blocks.append(block)
    if not blocks:
        raise ValueError("No fine-structure monomer blocks survived the quantum-number and parity selections")
    zero = min(float(np.min(block.energies)) for block in blocks) if energy_zero is None else float(energy_zero)
    return DiatomFSBasis(vib, tuple(blocks), zero, two_lambda_abs, two_S)


def prepare_diatom_fs(
    potential: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    *,
    r: tuple[float, float],
    n_dvr: int,
    n_podvr: int,
    vmax: int,
    vmin: int = 0,
    mass: float,
    two_jmax: int | None = None,
    two_j_values: Sequence[int] | None = None,
    two_lambda_abs: int,
    two_S: int,
    constants: Sequence[FSConstants] | FSConstants | FSConstantsTable | str | Path,
    reflection_parity: int = 1,
    fs_terms: Sequence["TensorTerm"] = (),
    energy_zero: float | None = None,
) -> DiatomFSBasis:
    """Prepare vibration through DVR/PODVR and diagonalize diatomic fine structure."""
    if not isinstance(vmin, int) or isinstance(vmin, bool) or vmin < 0 or vmin > vmax:
        raise ValueError(f"vmin must satisfy 0 <= vmin <= vmax ({vmax}), got {vmin}")
    if (two_jmax is None) == (two_j_values is None):
        raise ValueError("Specify exactly one of two_jmax or two_j_values")
    if two_jmax is not None:
        if not isinstance(two_jmax, int) or isinstance(two_jmax, bool) or two_jmax < 0:
            raise ValueError("two_jmax must be a nonnegative integer")
        if two_jmax % 2 != two_S % 2:
            raise ValueError("two_jmax must have the same integer/half-integer parity as two_S")
        if not build_primitive_states((0,), (two_jmax,), two_lambda_abs, two_S):
            raise ValueError("two_jmax is below the smallest allowed j for this electronic state")
        two_j_values = tuple(range(two_S % 2, two_jmax + 1, 2))
    assert two_j_values is not None
    dvr = build_sine_dvr(r[0], r[1], n_dvr, mass, potential)
    vib = build_VibPODVR(dvr, n_podvr, vmax)
    return build_diatom_fs_basis(
        vib,
        two_j_values,
        two_lambda_abs,
        two_S,
        constants,
        vmin=vmin,
        reflection_parity=reflection_parity,
        fs_terms=fs_terms,
        energy_zero=energy_zero,
    )


# ========================================================================================
# Diatomic hyperfine constants and rovibronic reduced tensors
# ========================================================================================
@dataclass(frozen=True)
class HFSConstants:
    """Diatomic hyperfine energy coefficients for one vibrational manifold (Hartree)."""

    orbital: tuple[float, float] = (0.0, 0.0)
    fermi: tuple[float, float] = (0.0, 0.0)
    spin_dipole: tuple[float, float] = (0.0, 0.0)
    spin_dipole_offdiag: tuple[float, float] = (0.0, 0.0)
    spin_rotation: tuple[float, float] = (0.0, 0.0)
    quadrupole: tuple[float, float] = (0.0, 0.0)
    quadrupole_offdiag: tuple[float, float] = (0.0, 0.0)
    spin_spin_scalar: float = 0.0
    spin_spin_dipole: float = 0.0

    def __post_init__(self) -> None:
        for name in SITE_CONSTANT_NAMES:
            values = getattr(self, name)
            if len(values) != 2 or not all(isfinite(x) for x in values):
                raise ValueError(f"{name} requires two finite site coefficients")
            object.__setattr__(self, name, tuple(float(x) for x in values))
        if not all(isfinite(getattr(self, name)) for name in PAIR_CONSTANT_NAMES):
            raise ValueError("Nuclear-pair hyperfine coefficients must be finite")

    @classmethod
    def from_unit(
        cls,
        unit: EnergyUnit,
        *,
        orbital: tuple[float, float] = (0.0, 0.0),
        fermi: tuple[float, float] = (0.0, 0.0),
        spin_dipole: tuple[float, float] = (0.0, 0.0),
        spin_dipole_offdiag: tuple[float, float] = (0.0, 0.0),
        spin_rotation: tuple[float, float] = (0.0, 0.0),
        quadrupole: tuple[float, float] = (0.0, 0.0),
        quadrupole_offdiag: tuple[float, float] = (0.0, 0.0),
        spin_spin_scalar: float = 0.0,
        spin_spin_dipole: float = 0.0,
    ) -> "HFSConstants":
        factor = energy_to_au(1.0, unit)
        values = cls(
            orbital,
            fermi,
            spin_dipole,
            spin_dipole_offdiag,
            spin_rotation,
            quadrupole,
            quadrupole_offdiag,
            spin_spin_scalar,
            spin_spin_dipole,
        )
        return cls(
            **{
                field.name: tuple(x * factor for x in value) if isinstance(value, tuple) else value * factor
                for field in fields(cls)
                for value in (getattr(values, field.name),)
            }
        )


@dataclass(frozen=True)
class HFSConstantsTable:
    """Discrete vibrational hyperfine constants (Hartree)."""

    entries: tuple[tuple[int, HFSConstants], ...]

    def __post_init__(self) -> None:
        levels = tuple(v for v, _ in self.entries)
        if any(v < 0 for v in levels) or levels != tuple(sorted(set(levels))):
            raise ValueError("Hyperfine tables require unique ascending nonnegative v values")

    def for_v(self, v: int) -> HFSConstants:
        for level, constants in self.entries:
            if level == v:
                return constants
        raise ValueError(f"No hyperfine constants were supplied for v={v}; available: {tuple(x[0] for x in self.entries)}")


def load_hfs_constants_csv(path: str | Path) -> HFSConstantsTable:
    """Read a long-format vibrational hyperfine constants CSV."""
    by_v: dict[int, dict[str, tuple[float, float] | float]] = {}
    seen: set[tuple[int, str, str]] = set()
    with Path(path).expanduser().open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(line for line in stream if not line.lstrip().startswith("#"))
        if tuple(x.strip() for x in reader.fieldnames or ()) != HFS_CONSTANT_COLUMNS:
            raise ValueError("Hyperfine CSV header must be v,nucleus,constant,value,unit")
        for number, row in enumerate(reader, 2):
            try:
                text_v, nucleus, name = row["v"].strip(), row["nucleus"].strip(), row["constant"].strip()
                v = int(text_v)
                value, unit = float(row["value"]), row["unit"].strip()
                if v < 0 or str(v) != text_v or not isfinite(value) or unit not in ENERGY_TO_AU:
                    raise ValueError("invalid v, value, or unit")
                if not ((name in SITE_CONSTANT_NAMES and nucleus in ("1", "2")) or (name in PAIR_CONSTANT_NAMES and nucleus == "pair")):
                    raise ValueError("invalid constant or nucleus designation")
                key = (v, nucleus, name)
                if key in seen:
                    raise ValueError("duplicate constant")
                seen.add(key)
                converted = energy_to_au(value, cast(EnergyUnit, unit))
                data = by_v.setdefault(v, {})
                if name in SITE_CONSTANT_NAMES:
                    pair = list(cast(tuple[float, float], data.get(name, (0.0, 0.0))))
                    pair[int(nucleus) - 1] = converted
                    data[name] = tuple(pair)
                else:
                    data[name] = converted
            except (ValueError, TypeError, AttributeError, KeyError) as error:
                raise ValueError(f"Invalid hyperfine CSV row {number}: {error}") from error
    if not by_v:
        raise ValueError("Hyperfine constants CSV contains no data")
    return HFSConstantsTable(tuple((v, HFSConstants(**data)) for v, data in sorted(by_v.items())))


@cache
def rovibronic_reduced_element(bra: FSState, ket: FSState, operator: RovibronicTensor) -> float:
    """Return one signed Hund-case-(a) rovibronic reduced tensor element."""
    if operator not in ("orbital", "spin", "spin_dipole", "spin_dipole_offdiag", "rotation", "axis", "quadrupole_offdiag"):
        raise ValueError(f"Unknown rovibronic hyperfine tensor {operator!r}")
    if bra.v != ket.v or bra.two_S != ket.two_S:
        return 0.0
    if operator == "rotation":
        j = ket.two_j / 2.0
        generator = sqrt(j * (j + 1) * (ket.two_j + 1)) if bra == ket else 0.0
        return generator - rovibronic_reduced_element(bra, ket, "spin")
    rank = 2 if operator in ("axis", "quadrupole_offdiag") else 1
    two_p = bra.two_omega - ket.two_omega
    if two_p % 2 or abs(two_p) > 2 * rank:
        return 0.0
    p, local = two_p // 2, 0.0
    same_electronic = bra.two_lambda == ket.two_lambda and bra.two_sigma == ket.two_sigma
    if operator in ("axis", "orbital") and same_electronic and p == 0:
        local = 1.0 if operator == "axis" else ket.two_lambda / 2.0
    elif operator == "quadrupole_offdiag":
        if abs(p) == 2 and bra.two_sigma == ket.two_sigma and bra.two_lambda == ket.two_lambda + 2 * p:
            local = 1.0
    elif operator == "spin_dipole_offdiag":
        if abs(p) == 1 and bra.two_lambda == ket.two_lambda + 4 * p and bra.two_sigma == ket.two_sigma - 2 * p:
            S, sigma = ket.two_S / 2.0, ket.two_sigma / 2.0
            local = p * sqrt(max(0.0, S * (S + 1) - sigma * (sigma - p))) / sqrt(2)
    elif operator in ("spin", "spin_dipole") and bra.two_lambda == ket.two_lambda:
        S, sigma = ket.two_S / 2.0, ket.two_sigma / 2.0
        if bra.two_sigma == ket.two_sigma + 2 * p:
            local = sigma if p == 0 else -p * sqrt(max(0.0, S * (S + 1) - sigma * (sigma + p))) / sqrt(2)
            if operator == "spin_dipole":
                local *= 2.0 if p == 0 else -1.0
    return (
        (-1.0) ** ((bra.two_j - bra.two_omega) // 2)
        * sqrt((bra.two_j + 1) * (ket.two_j + 1))
        * w3(bra.two_j, 2 * rank, ket.two_j, -bra.two_omega, two_p, ket.two_omega)
        * local
    )
