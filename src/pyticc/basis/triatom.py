from collections.abc import Iterator
from dataclasses import dataclass, field

import numpy as np
from loguru import logger
from numpy.typing import NDArray
from scipy.linalg import block_diag, eigh
from scipy.sparse import csr_matrix

from pyticc.basis.dvr import SineDVR, build_SineDVR, phase_fix
from pyticc.basis.podvr import VibPODVR, build_VibPODVR
from pyticc.matrix.triatom import TriatomHamiltonianData, TriatomPES, _radial_masses, get_hmat_triatom_unsym, prepare_triatom_hamiltonian
from pyticc.matrix.triatom_iterative import _sector_eigenpairs
from pyticc.pes.radau import Embedding, _grid_energies
from pyticc.system import MolInnerState, MonomerType


# ----------------------------------------------------------------------------------------
@dataclass(frozen=True)
class TriatomBlock:
    """
    Contracted eigenstates for one canonical triatomic (j, K) block.

    Members:
        j: int - triatomic rotational angular momentum
        K: int - canonical helicity, either 0 or 1
        qn: NDArray[np.int64] - primitive quantum numbers (j1, omega, v1, v2),
            shape (n_primitive, 4)
        coefficients: NDArray[np.float64] - contraction coefficients indexed as
            [chi, local_t], shape (n_primitive, n_state)
        t_indices: NDArray[np.int64] - global t index of every coefficient column,
            shape (n_state,)
    """

    j: int
    K: int
    qn: NDArray[np.int64]
    coefficients: NDArray[np.float64]
    t_indices: NDArray[np.int64]


# ----------------------------------------------------------------------------------------
@dataclass(frozen=True)
class TriatomBasis:
    """
    Contracted asymptotic eigenstates of a triatomic monomer.

    ``t`` is zero-based in Python. Non-finite entries in ``Eint`` represent states
    absent from the retained basis. Positive K blocks reuse the K=1 eigenvectors.
    Both parity-adapted K=0 sectors are retained so that the monomer basis is
    independent of the total scattering angular momentum and parity.

    Members:
        Eint: NDArray[np.float64] - internal energies indexed as Eint[j, t], shape
            (jmax + 1, tmax + 1)
        jmax: int - maximum triatomic rotational angular momentum
        tmax: int - maximum contracted-state index
        tmin: int - minimum contracted-state index
        embedding: Embedding - monomer frame
        exchange_parity: int - A2B exchange parity, or 0 for an ABC monomer
        K0_available: NDArray[np.bool_] | None - availability of each
            (p,j,t,K=0) state, shape (2,jmax + 1,tmax + 1); the leading index
            is 0 for p=-1 and 1 for p=+1
        positive_K_available: NDArray[np.bool_] | None - availability of each
            positive-K state, shape (jmax + 1, tmax + 1)
        positive_K_blocks: dict[int, TriatomBlock] - canonical K=1 blocks indexed by j
        K0_blocks: dict[tuple[int,int], TriatomBlock] - parity-adapted K=0
            blocks indexed by (j,p), where p is -1 or +1
        cos_theta: NDArray[np.float64] | None - bending quadrature coordinates in
            cos(theta), shape (n_theta,)
        theta_weights: NDArray[np.float64] | None - bending quadrature weights,
            shape (n_theta,)
    """

    type = MonomerType.TRIATOM
    Eint: NDArray[np.float64]
    jmax: int
    tmax: int
    tmin: int = 0
    exchange_parity: int = 0
    K0_available: NDArray[np.bool_] | None = None
    positive_K_available: NDArray[np.bool_] | None = None
    positive_K_blocks: dict[int, TriatomBlock] = field(default_factory=dict)
    K0_blocks: dict[tuple[int, int], TriatomBlock] = field(default_factory=dict)
    radial_1: VibPODVR | None = None
    radial_2: VibPODVR | None = None
    cos_theta: NDArray[np.float64] | None = None
    theta_weights: NDArray[np.float64] | None = None
    energy_shift: float = 0.0
    embedding: Embedding = "bisector_z"

    def __post_init__(self) -> None:
        if self.jmax < 0 or self.tmax < 0:
            message = f"jmax and tmax must be non-negative, but got jmax={self.jmax}, tmax={self.tmax}"
            logger.error(message)
            raise ValueError(message)
        if not 0 <= self.tmin <= self.tmax:
            message = f"tmin must satisfy 0 <= tmin <= tmax, but got tmin={self.tmin}, tmax={self.tmax}"
            logger.error(message)
            raise ValueError(message)
        if self.Eint.ndim != 2:
            message = f"Eint must be a two-dimensional array indexed as Eint[j, t], but got ndim={self.Eint.ndim}"
            logger.error(message)
            raise ValueError(message)
        if self.Eint.shape[0] <= self.jmax or self.Eint.shape[1] <= self.tmax:
            message = f"Eint shape {self.Eint.shape} does not cover jmax={self.jmax} and tmax={self.tmax}"
            logger.error(message)
            raise ValueError(message)
        if self.exchange_parity not in (-1, 0, 1):
            message = f"exchange_parity must be -1, 0, or 1, but got {self.exchange_parity}"
            logger.error(message)
            raise ValueError(message)
        finite = np.isfinite(self.Eint)
        if self.K0_available is None:
            K0_available = np.zeros((2, *finite.shape), dtype=np.bool_)
            for (j, parity), block in self.K0_blocks.items():
                K0_available[(parity + 1) // 2, j, block.t_indices] = True
            object.__setattr__(self, "K0_available", K0_available)
        elif self.K0_available.shape != (2, *finite.shape):
            message = f"K0_available must have shape {(2, *finite.shape)}, but got {self.K0_available.shape}"
            logger.error(message)
            raise ValueError(message)
        if self.positive_K_available is None:
            positive_K_available = np.zeros(finite.shape, dtype=np.bool_)
            for j, block in self.positive_K_blocks.items():
                positive_K_available[j, block.t_indices] = True
            object.__setattr__(self, "positive_K_available", positive_K_available)
        elif self.positive_K_available.shape != finite.shape:
            message = f"positive_K_available must have shape {finite.shape}, but got {self.positive_K_available.shape}"
            logger.error(message)
            raise ValueError(message)

        for (j, parity), block in self.K0_blocks.items():
            if parity not in (-1, 1) or block.j != j or block.K != 0:
                message = f"Invalid K=0 triatomic block key {(j, parity)} for block (j={block.j}, K={block.K})"
                logger.error(message)
                raise ValueError(message)
        for j, block in self.positive_K_blocks.items():
            if block.j != j or block.K != 1:
                message = f"Invalid positive-K triatomic block key {j} for block (j={block.j}, K={block.K})"
                logger.error(message)
                raise ValueError(message)

    def mis_iter(self, E_cut: float) -> Iterator[MolInnerState]:
        """Iterate over contracted ``(j, t)`` states below an energy cutoff."""
        for j in range(self.jmax + 1):
            for t in range(self.tmin, self.tmax + 1):
                energy = float(self.Eint[j, t])
                if np.isfinite(energy) and energy <= E_cut:
                    yield MolInnerState(j=j, t=t, Eint=energy)

    def energy(self, mis: MolInnerState, K: int) -> float:
        """Return the asymptotic energy of a contracted triatomic state."""
        if mis.t is None:
            message = "Triatomic inner state requires t"
            logger.error(message)
            raise ValueError(message)
        return float(self.Eint[mis.j, mis.t])

    def allows_K(self, mis: MolInnerState, K: int) -> bool:
        """Return whether a contracted state exists in any requested-helicity sector."""
        if mis.t is None:
            return False
        if K == 0:
            return bool(self.K0_available is not None and np.any(self.K0_available[:, mis.j, mis.t]))
        return bool(self.positive_K_available is not None and self.positive_K_available[mis.j, mis.t])

    def allows_K0(self, mis: MolInnerState, parity_block_sign: int) -> bool:
        """Return whether a contracted state exists in one parity-adapted K=0 sector."""
        if parity_block_sign not in (-1, 1):
            message = f"parity_block_sign must be -1 or 1, but got {parity_block_sign}"
            logger.error(message)
            raise ValueError(message)
        if mis.t is None:
            return False
        return bool(self.K0_available is not None and self.K0_available[(parity_block_sign + 1) // 2, mis.j, mis.t])

    def block(self, j: int, K: int, parity_block_sign: int | None = None) -> TriatomBlock:
        """Return one canonical positive-K or parity-adapted K=0 contraction block."""
        if K == 0:
            if parity_block_sign not in (-1, 1):
                message = "A K=0 triatomic block requires parity_block_sign=-1 or +1"
                logger.error(message)
                raise ValueError(message)
            try:
                return self.K0_blocks[(j, parity_block_sign)]
            except KeyError as error:
                message = f"Triatomic basis has no block for j={j}, K=0, parity_block_sign={parity_block_sign:+d}"
                logger.error(message)
                raise ValueError(message) from error
        try:
            return self.positive_K_blocks[j]
        except KeyError as error:
            message = f"Triatomic basis has no block for j={j}, K={K}"
            logger.error(message)
            raise ValueError(message) from error


# ----------------------------------------------------------------------------------------
def get_triatom_expansion(
    basis: TriatomBasis,
    j: int,
    K: int,
    t: int,
    *,
    parity_block_sign: int | None = None,
) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
    """
    Expand one contracted triatomic state in the unsymmetrized primitive basis.

    The returned primitive quantum numbers are ``(j1, omega, v1, v2)``. Both
    signs of omega and both radial permutations are expanded explicitly.

    Inputs:
        basis: TriatomBasis - contracted triatomic monomer basis
        j: int - triatomic rotational angular momentum
        K: int - system helicity
        t: int - zero-based contracted-state index
        parity_block_sign: int | None - parity sector p for K=0; unused for K>0

    Returns:
        qn: NDArray[np.int64] - unsymmetrized primitive quantum numbers, shape
            (n_primitive, 4)
        coefficients: NDArray[np.float64] - expansion coefficients, shape
            (n_primitive,)
    """
    block = basis.block(j, K, parity_block_sign)

    columns = np.flatnonzero(block.t_indices == t)
    if columns.size != 1:
        message = f"Triatomic state (j={j}, t={t}, K={K}) is not present in its contraction block"
        logger.error(message)
        raise ValueError(message)

    j1max = int(np.max(block.qn[:, 0]))
    vmax_1 = int(np.max(block.qn[:, 2]))
    vmax_2 = int(np.max(block.qn[:, 3]))
    if basis.exchange_parity and basis.embedding != "jacobi_z":
        vmax_1 = vmax_2 = max(vmax_1, vmax_2)
    qn = _unsym_qn(j, j1max, vmax_1, vmax_2)
    parity = 1 if K > 0 else int(parity_block_sign)
    transform = _symmetry_transform(qn, block.qn, K, parity, basis.exchange_parity, basis.embedding, j)
    coefficients = transform @ block.coefficients[:, int(columns[0])]
    return qn, np.asarray(coefficients, dtype=np.float64)


# ----------------------------------------------------------------------------------------
def _unsym_qn(j2: int, j1max: int, vmax_1: int, vmax_2: int) -> NDArray[np.int64]:
    """Enumerate unsymmetrized (j1, omega, v1, v2) states, shape (n_primitive, 4)."""
    states = [
        (j1, omega, v1, v2)
        for j1 in range(j1max + 1)
        for omega in range(-min(j1, j2), min(j1, j2) + 1)
        for v1 in range(vmax_1 + 1)
        for v2 in range(vmax_2 + 1)
    ]
    return np.asarray(states, dtype=np.int64)


# ----------------------------------------------------------------------------------------
def _adapted_qn(
    j2: int,
    K: int,
    j1max: int,
    vmax_1: int,
    vmax_2: int,
    parity_block_sign: int,
    exchange_parity: int,
    embedding: Embedding = "bisector_z",
) -> NDArray[np.int64]:
    """Enumerate symmetry-retained primitive states with shape (n_adapted, 4)."""
    states: list[tuple[int, int, int, int]] = []
    for j1 in range(j1max + 1):
        omega_max = min(j1, j2)
        omega_min = 0 if parity_block_sign == 1 else 1
        omega_values = range(omega_min, omega_max + 1) if K == 0 else range(-omega_max, omega_max + 1)
        for omega in omega_values:
            if embedding == "jacobi_z" and exchange_parity:
                # Exchange gives Rx(pi) and theta -> pi-theta. The product
                # of Wigner and Legendre phases is (-1)^(j2+j1).
                sign = exchange_parity * (-1) ** (j2 + j1)
                if K == 0 and sign != parity_block_sign:
                    continue
                if K > 0 and (omega < 0 or (omega == 0 and sign < 0)):
                    continue
                states.extend((j1, omega, a, b) for a in range(vmax_1 + 1) for b in range(vmax_2 + 1))
                continue
            for v1 in range(vmax_1 + 1):
                v2_max = vmax_2 if exchange_parity == 0 else min(v1, vmax_2)
                for v2 in range(v2_max + 1):
                    radial_parity = exchange_parity * (1 if omega % 2 == 0 else -1)
                    if embedding == "bisector_x" and exchange_parity:
                        radial_parity *= (-1) ** j2 * parity_block_sign
                        if K > 0 and omega != 0:
                            radial_parity = 1 if omega > 0 else -1
                    if exchange_parity != 0 and v1 == v2 and radial_parity != 1:
                        continue
                    states.append((j1, omega, v1, v2))
    return np.asarray(states, dtype=np.int64).reshape(-1, 4)


# ----------------------------------------------------------------------------------------
def _exchange_terms(
    l1: int, j: int, K: int, omega: int, v1: int, v2: int, parity: int, exchange: int, embedding: Embedding
) -> tuple[tuple[int, int, int, float], ...]:
    """Expand exchange partners (omega,v1,v2,weight) before K=0 parity adaptation."""
    # Rx(pi) exchanges the x-frame ends. Including signed Legendre functions
    # gives (-1)^(j+omega) and reverses omega, folded into parity at K=0.
    if embedding == "jacobi_z":
        if not exchange or K == 0 or omega == 0:
            return ((omega, v1, v2, 1.0),)
        return ((omega, v1, v2, 1 / np.sqrt(2)), (-omega, v1, v2, exchange * (-1) ** (j + l1) / np.sqrt(2)))
    reverse = embedding == "bisector_x"
    partner = -omega if reverse and K > 0 else omega
    if not exchange or (partner == omega and v1 == v2):
        return ((omega, v1, v2, 1.0),)
    sign = exchange * (-1) ** (abs(omega) + (j if reverse else 0))
    if reverse and K == 0:
        sign *= parity
    return ((omega, v1, v2, 1 / np.sqrt(2)), (partner, v2, v1, sign / np.sqrt(2)))


def _grid_expansion(basis: TriatomBasis, j: int, K: int, t: int, parity: int | None) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
    """Expand both radial permutations, leaving K=0 parity to the angular grid."""
    block = basis.block(j, K, parity)
    columns = np.flatnonzero(block.t_indices == t)
    if columns.size != 1:
        raise ValueError(f"Triatomic state (j={j}, t={t}, K={K}) is not present in its contraction block")
    coefficients = block.coefficients[:, int(columns[0])]
    if not basis.exchange_parity:
        return block.qn, coefficients
    states, weights = [], []
    for (l1, omega, a, b), c in zip(block.qn, coefficients, strict=True):
        for m, u, v, w in _exchange_terms(int(l1), j, K, int(omega), a, b, parity or 1, basis.exchange_parity, basis.embedding):
            states.append((l1, m, u, v))
            weights.append(c * w)
    return np.asarray(states, dtype=np.int64), np.asarray(weights, dtype=np.float64)


def _symmetry_transform(
    unsym_qn: NDArray[np.int64],
    adapted_qn: NDArray[np.int64],
    K: int,
    parity_block_sign: int,
    exchange_parity: int,
    embedding: Embedding = "bisector_z",
    j: int = 0,
) -> NDArray[np.float64]:
    """
    Transform symmetry-adapted primitive states into the unsymmetrized basis.

    Inputs:
        unsym_qn: NDArray[np.int64] - unsymmetrized states, shape (n_unsym, 4)
        adapted_qn: NDArray[np.int64] - adapted states, shape (n_adapted, 4)

    Returns:
        transform: NDArray[np.float64] - basis transformation, shape
            (n_unsym, n_adapted)
    """
    lookup = {tuple(int(value) for value in state): index for index, state in enumerate(unsym_qn)}
    transform = np.zeros((unsym_qn.shape[0], adapted_qn.shape[0]), dtype=np.float64)

    for column, (j1, omega, v1, v2) in enumerate(adapted_qn):
        for m, a, b, weight in _exchange_terms(int(j1), j, K, int(omega), v1, v2, parity_block_sign, exchange_parity, embedding):
            if K == 0 and m != 0:
                weight /= np.sqrt(2.0)
                transform[lookup[(j1, -m, a, b)], column] = parity_block_sign * weight
            transform[lookup[(j1, m, a, b)], column] = weight

    return transform


# ----------------------------------------------------------------------------------------
def _iterative_sector(
    data: TriatomHamiltonianData, qn: NDArray[np.int64], j: int, parity: int, exchange: int, embedding: Embedding, keep: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Separate signed angular parity from radial exchange in one K=0 block."""
    pairs, inverse = np.unique(qn[:, :2], axis=0, return_inverse=True)
    angular_qn = np.pad(pairs, ((0, 0), (0, 2)))
    signed_qn = _unsym_qn(j, int(pairs[:, 0].max()), 0, 0)
    rotation = _symmetry_transform(signed_qn, angular_qn, 0, parity, 0)
    n1, n2 = data.B.shape[0], data.C.shape[0]
    rows, cols, weights = [], [], []
    for col, (l1, m, a, b) in enumerate(qn):
        for _, r, s, w in _exchange_terms(int(l1), j, 0, int(m), a, b, parity, exchange, embedding):
            rows.append((inverse[col] * n1 + r) * n2 + s)
            cols.append(col)
            weights.append(w)
    projection = csr_matrix((weights, (rows, cols)), shape=(len(pairs) * n1 * n2, len(qn)))
    vals, vecs = _sector_eigenpairs(data, j, embedding, angular_qn, signed_qn, rotation, projection, keep)
    return vals, phase_fix(vecs)


def _diagonalize(H: NDArray[np.float64], n_state: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """
    Diagonalize a symmetric Hamiltonian and retain its lowest states.

    Inputs:
        H: NDArray[np.float64] - Hamiltonian, shape (n_basis, n_basis)
        n_state: int - requested number of eigenstates

    Returns:
        energies: NDArray[np.float64] - retained eigenvalues, shape (n_keep,)
        coefficients: NDArray[np.float64] - phase-fixed eigenvectors, shape
            (n_basis, n_keep)
    """
    n_keep = min(n_state, H.shape[0])
    energies, coefficients = eigh(H, subset_by_index=(0, n_keep - 1))
    return np.asarray(energies), phase_fix(coefficients)


# ----------------------------------------------------------------------------------------
def _match_K0_states(
    K0_energies: NDArray[np.float64],
    positive_energies: NDArray[np.float64],
    tolerance: float,
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """
    Pair K=0 states with positive-K labels only when their energies agree.

    Inputs:
        K0_energies: NDArray[np.float64] - K=0 eigenvalues, shape (n_K0,)
        positive_energies: NDArray[np.float64] - canonical K=1 eigenvalues, shape
            (n_positive,)
        tolerance: float - largest accepted absolute energy difference

    Returns:
        K0_rows: NDArray[np.int64] - matched K=0 positions, shape (n_match,)
        positive_columns: NDArray[np.int64] - corresponding positive-K positions,
            shape (n_match,)
    """
    difference = np.abs(K0_energies[:, None] - positive_energies[None, :])
    candidates = np.argwhere(difference <= tolerance)
    candidates = candidates[np.argsort(difference[candidates[:, 0], candidates[:, 1]])]
    matched_rows: list[int] = []
    matched_columns: list[int] = []

    for row, column in candidates:
        if int(row) in matched_rows or int(column) in matched_columns:
            continue
        matched_rows.append(int(row))
        matched_columns.append(int(column))

    order = np.argsort(matched_columns)
    return np.asarray(matched_rows, dtype=np.int64)[order], np.asarray(matched_columns, dtype=np.int64)[order]


# ----------------------------------------------------------------------------------------
def build_TriatomBasis(
    potential: TriatomPES,
    dvr_1: SineDVR,
    dvr_2: SineDVR,
    n_podvr: tuple[int, int],
    vmax: tuple[int, int],
    masses: tuple[float, float, float],
    equilibrium: tuple[float, float, float],
    n_theta: int,
    j1max: int,
    j2max: int,
    tmax: int,
    exchange_parity: int = 0,
    energy_zero: float | None = None,
    matching_tolerance: float = 1.0e-8,
    Kmax: int | None = None,
    embedding: Embedding = "bisector_z",
) -> TriatomBasis:
    r"""
    Solve the contracted rovibrational eigenstates of a triatomic monomer.

    Formula:
        |j2 t K> = sum_chi T_chi,t^(j2 K) |chi j2 K>

    Jacobi exchange sectors and large Kmax=0 problems merge the K=0
    parity spectra directly. The latter use iterative low eigenpairs.
    Otherwise K=1 defines the global t labels for j2>0.
    All positive K blocks reuse the K=1 eigenvectors.

    Inputs:
        potential: TriatomPES - monomer PES accepting (3, n_point) internal
            coordinates (Radau or Jacobi as in prepare_Triatom) in bohr and radians
            and returning (n_point,) energies in Hartree
        dvr_1: SineDVR - first one-dimensional reference calculation
        dvr_2: SineDVR - second one-dimensional reference calculation
        n_podvr: tuple[int, int] - retained PODVR sizes for r1 and r2
        vmax: tuple[int, int] - maximum reference vibrational quantum numbers
        masses: tuple[float, float, float] - masses of atoms A, B, and C in atomic units
        equilibrium: tuple[float, float, float] - equilibrium (r1, r2, theta1)
        n_theta: int - number of bending Gauss-Legendre grids
        j1max: int - maximum bending angular momentum
        j2max: int - maximum triatomic rotational angular momentum
        tmax: int - maximum retained contracted-state index
        embedding: Embedding - monomer frame
        exchange_parity: int - A2B exchange parity, or 0 for ABC
        energy_zero: float | None - energy subtracted from every level; lowest level when None
        matching_tolerance: float - maximum K=0/K=1 matching error in atomic units
        Kmax: int | None - retained helicity maximum; 0 constructs a K=0-only
            basis, while None or a positive value preserves positive-K blocks

    Returns:
        basis: TriatomBasis - contracted basis with Eint shape
            (j2max + 1,tmax + 1), K0_available shape
            (2,j2max + 1,tmax + 1), and positive_K_available shape
            (j2max + 1,tmax + 1)
    """
    if exchange_parity not in (-1, 0, 1):
        message = f"exchange_parity must be -1, 0, or 1, but got {exchange_parity}"
        logger.error(message)
        raise ValueError(message)
    if Kmax is not None and Kmax < 0:
        message = f"Kmax must be non-negative or None, but got {Kmax}"
        logger.error(message)
        raise ValueError(message)
    if matching_tolerance < 0.0:
        message = f"matching_tolerance must be non-negative, but got {matching_tolerance}"
        logger.error(message)
        raise ValueError(message)
    if embedding == "jacobi_z" and exchange_parity and masses[0] != masses[2]:
        raise ValueError("Jacobi exchange requires equal end masses")
    if embedding != "jacobi_z" and exchange_parity != 0 and (n_podvr[0] != n_podvr[1] or vmax[0] != vmax[1]):
        message = "A2B exchange symmetry requires identical radial basis sizes"
        logger.error(message)
        raise ValueError(message)

    radial_1 = build_VibPODVR(dvr_1, n_podvr[0], vmax[0])
    radial_2 = build_VibPODVR(dvr_2, n_podvr[1], vmax[1])
    data = prepare_triatom_hamiltonian(potential, radial_1, radial_2, masses, equilibrium, n_theta, j1max, embedding)
    n_state = tmax + 1
    Eint = np.full((j2max + 1, n_state), np.inf, dtype=np.float64)
    K0_available = np.zeros((2, *Eint.shape), dtype=np.bool_)
    positive_K_available = np.zeros(Eint.shape, dtype=np.bool_)
    positive_K_blocks: dict[int, TriatomBlock] = {}
    K0_blocks: dict[tuple[int, int], TriatomBlock] = {}
    ground_energy: float | None = None

    iterative = Kmax == 0 and (j1max + 1) * (vmax[0] + 1) * (vmax[1] + 1) >= max(128, 8 * n_state)
    for j2 in range(j2max + 1):
        if iterative or (embedding == "jacobi_z" and exchange_parity):
            # Only Jacobi exchange blocks can reuse the K=0 pairs for K>0.
            sectors = []
            for parity in (1, -1):
                qn = _adapted_qn(j2, 0, j1max, *vmax, parity, exchange_parity, embedding)
                if not qn.size:
                    continue
                if iterative:
                    values, vectors = _iterative_sector(data, qn, j2, parity, exchange_parity, embedding, min(n_state, len(qn)))
                    sectors.append((parity, qn, values, vectors))
                    continue
                h = get_hmat_triatom_unsym(data, j2, qn, embedding)
                # Both signed partners of |omega|=1 couple to omega=0.
                if parity == 1:
                    zero, one = np.flatnonzero(qn[:, 1] == 0), np.flatnonzero(qn[:, 1] == 1)
                    h[np.ix_(zero, one)] *= np.sqrt(2)
                    h[np.ix_(one, zero)] *= np.sqrt(2)
                values, vectors = _diagonalize(h, n_state)
                sectors.append((parity, qn, values, vectors))
                del h
            if not sectors:
                continue
            energies = np.concatenate([sector[2] for sector in sectors])
            order = np.argsort(energies, kind="stable")[:n_state]
            Eint[j2, : order.size] = energies[order]
            if j2 == 0:
                ground_energy = float(energies[order[0]])
            offset = 0
            for parity, qn, values, vectors in sectors:
                indices = np.flatnonzero((order >= offset) & (order < offset + values.size))
                if indices.size:
                    K0_available[(parity + 1) // 2, j2, indices] = True
                    K0_blocks[j2, parity] = TriatomBlock(j=j2, K=0, qn=qn, coefficients=vectors[:, order[indices] - offset], t_indices=indices)
                offset += values.size
            if j2 and Kmax != 0:
                positive_K_available[j2, : order.size] = True
                positive_K_blocks[j2] = TriatomBlock(
                    j=j2,
                    K=1,
                    qn=np.vstack([s[1] for s in sectors]),
                    coefficients=block_diag(*(s[3] for s in sectors))[:, order],
                    t_indices=np.arange(order.size),
                )
            logger.info(f"Solved parity-resolved eigenstates for j={j2}")
            continue
        unsym_qn = _unsym_qn(j2, j1max, vmax[0], vmax[1])
        H_unsym = get_hmat_triatom_unsym(data, j2, unsym_qn, embedding)

        if j2 == 0:
            K0_qn = _adapted_qn(j2, 0, j1max, vmax[0], vmax[1], 1, exchange_parity, embedding)
            if K0_qn.size:
                K0_transform = _symmetry_transform(unsym_qn, K0_qn, 0, 1, exchange_parity, embedding, j2)
                K0_energies, K0_coefficients = _diagonalize(K0_transform.T @ H_unsym @ K0_transform, n_state)
                t_indices = np.arange(K0_energies.size, dtype=np.int64)
                Eint[j2, t_indices] = K0_energies
                K0_available[1, j2, t_indices] = True
                K0_blocks[(j2, 1)] = TriatomBlock(
                    j=j2,
                    K=0,
                    qn=K0_qn,
                    coefficients=K0_coefficients,
                    t_indices=t_indices,
                )
                ground_energy = float(K0_energies[0])
        else:
            positive_qn = _adapted_qn(j2, 1, j1max, vmax[0], vmax[1], 1, exchange_parity, embedding)
            positive_transform = _symmetry_transform(unsym_qn, positive_qn, 1, 1, exchange_parity, embedding, j2)
            positive_H = positive_transform.T @ H_unsym @ positive_transform
            if Kmax == 0:
                n_keep = min(n_state, positive_H.shape[0])
                positive_energies = np.asarray(eigh(positive_H, subset_by_index=(0, n_keep - 1), eigvals_only=True))
                positive_coefficients = None
            else:
                positive_energies, positive_coefficients = _diagonalize(positive_H, n_state)
            t_indices = np.arange(positive_energies.size, dtype=np.int64)
            Eint[j2, t_indices] = positive_energies
            if Kmax != 0:
                if positive_coefficients is None:
                    raise RuntimeError("Positive-K coefficients were not computed for a retained block")
                positive_K_blocks[j2] = TriatomBlock(
                    j=j2,
                    K=1,
                    qn=positive_qn,
                    coefficients=positive_coefficients,
                    t_indices=t_indices,
                )
                positive_K_available[j2, t_indices] = True

            parity_data: list[tuple[int, NDArray[np.int64], NDArray[np.float64], NDArray[np.float64]]] = []
            for parity in (-1, 1):
                K0_qn = _adapted_qn(j2, 0, j1max, vmax[0], vmax[1], parity, exchange_parity, embedding)
                if not K0_qn.size:
                    continue
                K0_transform = _symmetry_transform(unsym_qn, K0_qn, 0, parity, exchange_parity, embedding, j2)
                K0_energies, K0_coefficients = _diagonalize(K0_transform.T @ H_unsym @ K0_transform, n_state)
                parity_data.append((parity, K0_qn, K0_energies, K0_coefficients))

            if not parity_data:
                raise RuntimeError(f"No K=0 symmetry-adapted states exist for j={j2}")
            combined_energies = np.concatenate([values[2] for values in parity_data])
            matched_rows, matched_columns = _match_K0_states(combined_energies, positive_energies, matching_tolerance)
            if matched_columns.size != positive_energies.size:
                message = (
                    f"Only {matched_columns.size} of {positive_energies.size} K=0 states for j={j2} "
                    f"matched the canonical K=1 energies within tolerance {matching_tolerance:.3e}"
                )
                logger.error(message)
                raise ValueError(message)
            offset = 0
            for parity, K0_qn, K0_energies, K0_coefficients in parity_data:
                selected = (matched_rows >= offset) & (matched_rows < offset + K0_energies.size)
                local_rows = matched_rows[selected] - offset
                parity_t_indices = matched_columns[selected]
                if local_rows.size:
                    K0_available[(parity + 1) // 2, j2, parity_t_indices] = True
                    K0_blocks[(j2, parity)] = TriatomBlock(
                        j=j2,
                        K=0,
                        qn=K0_qn,
                        coefficients=K0_coefficients[:, local_rows],
                        t_indices=parity_t_indices,
                    )
                offset += K0_energies.size

        logger.info(f"Solved triatomic eigenstates for j={j2}")

    finite = np.isfinite(Eint)
    shift = ground_energy if energy_zero is None else float(energy_zero)
    if shift is None:
        message = "Could not determine the triatomic reference energy"
        logger.error(message)
        raise ValueError(message)
    Eint[finite] -= shift
    return TriatomBasis(
        Eint=Eint,
        jmax=j2max,
        tmax=tmax,
        exchange_parity=exchange_parity,
        embedding=embedding,
        K0_available=K0_available,
        positive_K_available=positive_K_available,
        positive_K_blocks=positive_K_blocks,
        K0_blocks=K0_blocks,
        radial_1=radial_1,
        radial_2=radial_2,
        cos_theta=data.cos_theta,
        theta_weights=data.theta_weights,
        energy_shift=shift,
    )


# ----------------------------------------------------------------------------------------
def prepare_Triatom(
    potential: TriatomPES | None,
    *,
    r: tuple[tuple[float, float], tuple[float, float]],
    n_dvr: tuple[int, int],
    n_podvr: tuple[int, int],
    vmax: tuple[int, int],
    masses: tuple[float, float, float],
    equilibrium: tuple[float, float, float],
    n_theta: int,
    j1max: int,
    j2max: int,
    tmax: int,
    exchange_parity: int = 0,
    energy_zero: float | None = None,
    matching_tolerance: float = 1.0e-8,
    Kmax: int | None = None,
    embedding: Embedding = "bisector_z",
) -> TriatomBasis:
    r"""
    Prepare a contracted triatomic monomer basis from one physical monomer PES.

    The two one-dimensional sine-DVR reference potentials are slices of the
    supplied three-dimensional monomer potential. Users therefore specify the
    physical PES and equilibrium geometry once instead of constructing two
    coordinate-fixing callbacks.

    Formula:
        V_1(r_1) = V_ABC(r_1, r_2,eq, theta_1,eq)
        V_2(r_2) = V_ABC(r_1,eq, r_2, theta_1,eq)

    Here ``V_ABC`` and ``V_1``, ``V_2`` are in atomic units; ``r_1`` and
    ``r_2`` are radial lengths in bohr, and ``theta_1`` is in radians. The
    resulting one-dimensional Hamiltonians are
    ``h_i = -(2 m_i)^-1 d^2/dr_i^2 + V_i`` with ``m_1=m_A`` and ``m_2=m_C``.

    In jacobi_z use R from A to C and r from the AC center of mass to B.
    With M=m_A+m_C the radial masses instead are m_A*m_C/M and M*m_B/(M+m_B).

    Inputs:
        potential: TriatomPES | None - monomer PES accepting internal coordinates
            q[:, g] = (r1, r2, theta) for either Radau bisector, or (R_AC, r_B, theta)
            for jacobi_z, in bohr and radians. Return Hartree energies of shape
            (n_point,) for input shape (3, n_point). None raises an error.
        r: tuple[tuple[float,float],tuple[float,float]] - sine-DVR boundaries for
            r1 and r2 in bohr
        n_dvr: tuple[int,int] - primitive sine-DVR sizes for r1 and r2
        n_podvr: tuple[int,int] - retained PODVR sizes for r1 and r2
        vmax: tuple[int,int] - maximum reference vibrational quantum numbers
        masses: tuple[float,float,float] - masses of atoms A, B, and C in atomic units
        equilibrium: tuple[float,float,float] - equilibrium (r1, r2, theta1) in
            bohr, bohr, and radians
        n_theta: int - number of bending Gauss-Legendre grids
        j1max: int - maximum bending angular momentum
        j2max: int - maximum triatomic rotational angular momentum
        tmax: int - maximum retained contracted-state index
        embedding: Embedding - monomer frame
        exchange_parity: int - A2B exchange parity, or 0 for ABC
        energy_zero: float | None - energy subtracted from every level; lowest
            level when None
        matching_tolerance: float - maximum K=0/K=1 matching error in atomic units
        Kmax: int | None - retained helicity maximum; use 0 for a J=0 or
            explicitly K=0-only contracted basis

    Returns:
        basis: TriatomBasis - contracted basis containing both K=0 parity sectors
    """
    if potential is None:
        message = "Triatomic monomer preparation requires a monomer potential"
        logger.error(message)
        raise ValueError(message)

    equilibrium_array = np.asarray(equilibrium, dtype=np.float64)
    if equilibrium_array.shape != (3,) or not np.all(np.isfinite(equilibrium_array)):
        message = f"equilibrium must contain three finite values, but got {equilibrium!r}"
        logger.error(message)
        raise ValueError(message)

    def reference_potential(radial_index: int) -> TriatomPES:
        def evaluate(radial: NDArray[np.float64]) -> NDArray[np.float64]:
            radial_array = np.asarray(radial, dtype=np.float64)
            coordinates = np.broadcast_to(equilibrium_array[:, None], (3, radial_array.size)).copy()
            coordinates[radial_index] = radial_array
            return _grid_energies(potential(coordinates), radial_array.size, "Triatom potential")

        return evaluate

    mass_1, mass_2 = _radial_masses(masses, embedding)
    dvr_1 = build_SineDVR(r[0][0], r[0][1], n_dvr[0], mass_1, reference_potential(0))
    dvr_2 = build_SineDVR(r[1][0], r[1][1], n_dvr[1], mass_2, reference_potential(1))
    return build_TriatomBasis(
        potential=potential,
        dvr_1=dvr_1,
        dvr_2=dvr_2,
        n_podvr=n_podvr,
        vmax=vmax,
        masses=masses,
        equilibrium=equilibrium,
        n_theta=n_theta,
        j1max=j1max,
        j2max=j2max,
        tmax=tmax,
        exchange_parity=exchange_parity,
        embedding=embedding,
        energy_zero=energy_zero,
        matching_tolerance=matching_tolerance,
        Kmax=Kmax,
    )


# ----------------------------------------------------------------------------------------
