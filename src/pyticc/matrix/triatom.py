"""Triatomic Radau and Jacobi Hamiltonians."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from pyticc.basis.angle import gauss_legendre_dvr, lambda_minus, lambda_plus, norm_YjK
from pyticc.basis.podvr import VibPODVR
from pyticc.pes.radau import Embedding, _grid_energies

TriatomPES = Callable[[NDArray[np.float64]], NDArray[np.float64]]


# ----------------------------------------------------------------------------------------
@dataclass(frozen=True)
class TriatomHamiltonianData:
    """
    PES and quadrature data shared by all triatomic Hamiltonian blocks.

    Members:
        radial_1: VibPODVR - first radial vibrational basis
        radial_2: VibPODVR - second radial vibrational basis
        cos_theta: NDArray[np.float64] - Gauss-Legendre grids in cos(theta1), shape
            (n_theta,)
        theta_weights: NDArray[np.float64] - Gauss-Legendre weights, shape
            (n_theta,)
        V_res: NDArray[np.float64] - residual monomer potential on (r1, r2, theta1),
            shape (n_r1, n_r2, n_theta)
        B: NDArray[np.float64] - first inverse-square radial matrix, shape
            (n_v1, n_v1)
        C: NDArray[np.float64] - second inverse-square radial matrix, shape
            (n_v2, n_v2)
        angular: dict[int, NDArray[np.float64]] - normalized associated Legendre
            functions; each value has shape (n_theta, j1max + 1)
    """

    radial_1: VibPODVR
    radial_2: VibPODVR
    cos_theta: NDArray[np.float64]
    theta_weights: NDArray[np.float64]
    V_res: NDArray[np.float64]
    B: NDArray[np.float64]
    C: NDArray[np.float64]
    angular: dict[int, NDArray[np.float64]]


# ----------------------------------------------------------------------------------------
def _radial_masses(masses: tuple[float, float, float], embedding: Embedding) -> tuple[float, float]:
    """Return the masses for both radial derivatives and inverse squares."""
    a, b, c = masses
    if embedding == "jacobi_z":
        return a * c / (a + c), (a + c) * b / (a + b + c)
    if embedding not in ("bisector_z", "bisector_x"):
        raise ValueError(f"Unknown triatomic embedding {embedding!r}")
    return a, c


def prepare_triatom_hamiltonian(
    potential: TriatomPES,
    radial_1: VibPODVR,
    radial_2: VibPODVR,
    masses: tuple[float, float, float],
    equilibrium: tuple[float, float, float],
    n_theta: int,
    j1max: int,
    embedding: Embedding = "bisector_z",
) -> TriatomHamiltonianData:
    r"""
    Prepare the shared quadrature data for the triatomic Hamiltonian.

    The reference angular formulas use the bisector-z MF frame made
    explicit in the 2+3 reference: ``z_MF`` is antiparallel to
    ``r1 * vector_r2 + r2 * vector_r1``. They must not be combined with the
    obsolete ABC+D Cartesian embedding that aligns ``z_MF`` with OB.

    Formula:
        V_res(r1,r2,theta1) = V_ABC(r1,r2,theta1) - V1(r1) - V2(r2)
        B_v'v = <v'|1/(2 m_A r1^2)|v>
        C_v'v = <v'|1/(2 m_C r2^2)|v>

    Inputs:
        potential: TriatomPES - vectorized monomer PES mapping coordinates with
            shape (3, n_point) to values with shape (n_point,)
        radial_1: VibPODVR - first radial vibrational basis
        radial_2: VibPODVR - second radial vibrational basis
        masses: tuple[float, float, float] - masses of atoms A, B, and C in atomic units
        equilibrium: tuple[float, float, float] - equilibrium (r1, r2, theta1) in atomic units and radians
        n_theta: int - number of Gauss-Legendre grids in cos(theta1)
        embedding: Embedding - Jacobi replaces m_A,m_C by the AC and B-AC reduced masses
        j1max: int - maximum bending angular momentum

    Returns:
        data: TriatomHamiltonianData - reusable data with a residual-potential grid
            of shape (n_r1, n_r2, n_theta), radial matrices of shapes
            (n_v1, n_v1) and (n_v2, n_v2), and angular arrays with leading shape
            (n_theta, ...)
    """
    cos_theta, theta_weights = gauss_legendre_dvr(-1.0, 1.0, n_theta)
    theta = np.arccos(cos_theta)
    r1_eq, r2_eq, theta_eq = equilibrium

    r1_grid, r2_grid, theta_grid = np.meshgrid(radial_1.grids, radial_2.grids, theta, indexing="ij")
    coordinates = np.stack((r1_grid.reshape(-1), r2_grid.reshape(-1), theta_grid.reshape(-1)))
    V_ABC = _grid_energies(potential(coordinates), coordinates.shape[1], "Triatom potential").reshape(r1_grid.shape)

    coordinates_1 = np.stack(
        (
            radial_1.grids,
            np.full(radial_1.grids.size, r2_eq),
            np.full(radial_1.grids.size, theta_eq),
        )
    )
    coordinates_2 = np.stack(
        (
            np.full(radial_2.grids.size, r1_eq),
            radial_2.grids,
            np.full(radial_2.grids.size, theta_eq),
        )
    )
    V_1 = _grid_energies(potential(coordinates_1), coordinates_1.shape[1], "Triatom potential")
    V_2 = _grid_energies(potential(coordinates_2), coordinates_2.shape[1], "Triatom potential")
    V_res = V_ABC - V_1[:, None, None] - V_2[None, :, None]

    mass_A, mass_C = _radial_masses(masses, embedding)
    P = radial_1.wavefunctions
    Q = radial_2.wavefunctions
    B = np.einsum("pa,p,pb->ab", P, 1.0 / (2.0 * mass_A * radial_1.grids**2), P, optimize=True)
    C = np.einsum("pa,p,pb->ab", Q, 1.0 / (2.0 * mass_C * radial_2.grids**2), Q, optimize=True)
    angular = {
        omega: np.column_stack(
            [np.asarray(norm_YjK(j1, omega, cos_theta), dtype=np.float64) if j1 >= abs(omega) else np.zeros(n_theta) for j1 in range(j1max + 1)]
        )
        for omega in range(-j1max, j1max + 1)
    }

    return TriatomHamiltonianData(
        radial_1=radial_1,
        radial_2=radial_2,
        cos_theta=cos_theta,
        theta_weights=theta_weights,
        V_res=V_res,
        B=B,
        C=C,
        angular=angular,
    )


# ----------------------------------------------------------------------------------------
def _angular_kinetic_matrix(
    data: TriatomHamiltonianData,
    j1max: int,
    kind: str,
    omega: int,
) -> NDArray[np.float64]:
    r"""Evaluate one D--H angular kinetic matrix on the stored bending grid.

    The normalized associated Legendre functions satisfy
    ``integral_-1^1 Theta_j^m(x) Theta_l^m(x) dx = delta_jl``. With
    ``x=cos(theta)``, the matrices are

    Formula:
        E[j',j;Omega]   = integral Theta_j'^Omega(x)
                            (1+x)^-1 Theta_j^Omega(x) dx,
        D+/-[j',j;Omega] = integral Theta_j'^(Omega+/-1)(x)
                            x(1-x^2)^-1/2 Theta_j^Omega(x) dx,
        F+/-[j',j;Omega] = integral Theta_j'^(Omega+/-2)(x)
                            (1+x)^-1 Theta_j^Omega(x) dx,
        G+/-[j',j;Omega] = integral Theta_j'^(Omega+/-1)(x)
                            (1-x^2)^-1/2 Theta_j^Omega(x) dx,
        H+/-[j',j;Omega] = integral Theta_j'^(Omega+/-2)(x)
                            Theta_j^Omega(x) dx.

    Gauss--Legendre nodes lie strictly inside (-1,1). In particular, E for
    Omega=0 is evaluated on the complete stored bending DVR because its
    integrand is singular at x=-1; it must not use the lower exact quadrature
    order available to the polynomial D, F, G, and H cases.

    Inputs:
        data: TriatomHamiltonianData - bending nodes, weights, and angular basis
        j1max: int - largest bending angular momentum included in the matrix
        kind: str - one of E, Dp, Dm, Fp, Fm, Gp, Gm, Hp, or Hm
        omega: int - ket projection Omega

    Returns:
        matrix: NDArray[np.float64] - angular matrix indexed as [j',j], shape
            (j1max + 1,j1max + 1)
    """
    x = data.cos_theta
    if np.any(x <= -1.0) or np.any(x >= 1.0):
        raise ValueError("Triatomic angular kinetic matrices require open Gauss-Legendre nodes in (-1,1)")
    sin_theta = np.sqrt((1.0 - x) * (1.0 + x))
    if kind == "E":
        omega_prime = omega
        factor = np.divide(1.0, 1.0 + x)
    elif kind == "Dp":
        omega_prime = omega + 1
        factor = x / sin_theta
    elif kind == "Dm":
        omega_prime = omega - 1
        factor = x / sin_theta
    elif kind == "Fp":
        omega_prime = omega + 2
        factor = np.divide(1.0, 1.0 + x)
    elif kind == "Fm":
        omega_prime = omega - 2
        factor = np.divide(1.0, 1.0 + x)
    elif kind == "Gp":
        omega_prime = omega + 1
        factor = 1.0 / sin_theta
    elif kind == "Gm":
        omega_prime = omega - 1
        factor = 1.0 / sin_theta
    elif kind == "Hp":
        omega_prime = omega + 2
        factor = np.ones_like(x)
    elif kind == "Hm":
        omega_prime = omega - 2
        factor = np.ones_like(x)
    else:
        raise ValueError(f"Unknown triatomic angular kinetic matrix kind {kind!r}")

    if not np.all(np.isfinite(factor)):
        raise FloatingPointError(f"Non-finite {kind} angular factor on the bending quadrature")
    if abs(omega_prime) > j1max:
        return np.zeros((j1max + 1, j1max + 1), dtype=np.float64)
    bra = data.angular[omega_prime][:, : j1max + 1]
    ket = data.angular[omega][:, : j1max + 1]
    return np.asarray(bra.T @ ((data.theta_weights * factor)[:, None] * ket), dtype=np.float64)


# ----------------------------------------------------------------------------------------
def get_hmat_triatom_unsym(
    data: TriatomHamiltonianData,
    j2: int,
    qn: NDArray[np.int64],
    embedding: Embedding = "bisector_z",
) -> NDArray[np.float64]:
    r"""
    Construct one unsymmetrized triatomic monomer Hamiltonian block.

    Formula:
        h_ABC = h1 + h2 + T_vr + V_res

    In Jacobi vector-z coordinates, at fixed l=j1, j=j2 and m=omega,
    T_mm = (B+C)l(l+1)+B[j(j+1)-2m^2],
    T_(m+1,m) = -B sqrt((l-m)(l+m+1)(j-m)(j+m+1)).
    Here B,C are inverse-square energies for AC and B-AC, respectively.
    The transpose gives the reverse coupling. All other kinetic blocks vanish.

    The Radau rovibrational kinetic matrix uses Eq. (20) and the residual potential uses
    Eq. (23) of the ABC+D reference. Only Delta Omega = 0, +/-1, +/-2 kinetic
    couplings are generated. For bisector-x, reversing the second Radau
    vector maps theta to pi-theta without changing its Laplacian. A further
    pi rotation around z gives (x,z) = (-cos(theta/2), +/-sin(theta/2))
    with the minus sign for atom A. The Legendre phase (-1)^(j1+omega)
    and rotation phase (-1)^omega give U=(-1)^j1. Thus the kinetic
    matrix is U T_z U, while V stays at physical theta.

    Inputs:
        data: TriatomHamiltonianData - shared radial, angular, and PES data
        j2: int - total rotational angular momentum of the triatomic monomer
        embedding: Embedding - monomer frame
        qn: NDArray[np.int64] - unsymmetrized primitive quantum numbers
            (j1, omega, v1, v2), shape (n_primitive, 4)

    Returns:
        H: NDArray[np.float64] - real symmetric Hamiltonian matrix, shape
            (n_primitive, n_primitive)
    """
    if embedding not in ("bisector_z", "bisector_x", "jacobi_z"):
        raise ValueError(f"Unknown triatomic embedding {embedding!r}")
    n = qn.shape[0]
    H = np.zeros((n, n), dtype=np.float64)
    lookup = {tuple(int(value) for value in state): index for index, state in enumerate(qn)}
    vmax_1 = data.radial_1.energies.size - 1
    vmax_2 = data.radial_2.energies.size - 1
    j1max = max(int(np.max(qn[:, 0])), 0)
    angular_matrices: dict[tuple[str, int], NDArray[np.float64]] = {}

    def angular_matrix(kind: str, omega: int) -> NDArray[np.float64]:
        """Return and cache one j1-space angular coupling matrix, shape (n_j1, n_j1)."""
        key = (kind, omega)
        if key in angular_matrices:
            return angular_matrices[key]
        result = _angular_kinetic_matrix(data, j1max, kind, omega)
        if embedding == "bisector_x":
            phase = (-1.0) ** np.arange(j1max + 1)
            result = phase[:, None] * result * phase[None, :]
        angular_matrices[key] = result
        return result

    for index, (_, _, v1, v2) in enumerate(qn):
        H[index, index] += data.radial_1.energies[v1] + data.radial_2.energies[v2]

    sqrt_weight = np.sqrt(data.theta_weights)
    V_flat = data.V_res.reshape(-1)
    for omega in sorted({int(value) for value in qn[:, 1]}):
        indices = np.flatnonzero(qn[:, 1] == omega)
        grid_basis = np.empty((indices.size, V_flat.size), dtype=np.float64)
        for local, index in enumerate(indices):
            j1, _, v1, v2 = qn[index]
            values = (
                data.radial_1.wavefunctions[:, v1, None, None]
                * data.radial_2.wavefunctions[None, :, v2, None]
                * (sqrt_weight * data.angular[omega][:, j1])[None, None, :]
            )
            grid_basis[local] = values.reshape(-1)
        H[np.ix_(indices, indices)] += (grid_basis * V_flat[None, :]) @ grid_basis.T

    if embedding == "jacobi_z":
        # Wang & Carrington (2017), Eq. (21). Only l'=l contributes.
        for ket, (l1, m, a, b) in enumerate(qn):
            ll = l1 * (l1 + 1)
            for u in range(vmax_1 + 1):
                bra = lookup.get((l1, m, u, b))
                if bra is not None:
                    H[bra, ket] += data.B[u, a] * (ll + j2 * (j2 + 1) - 2 * m * m)
                upper = lookup.get((l1, m + 1, u, b))
                if upper is not None:
                    coupling = -data.B[u, a] * lambda_plus(int(l1), int(m)) * lambda_plus(j2, int(m))
                    H[upper, ket] += coupling
                    H[ket, upper] += coupling
            for v in range(vmax_2 + 1):
                bra = lookup.get((l1, m, a, v))
                if bra is not None:
                    H[bra, ket] += data.C[v, b] * ll
        return 0.5 * (H + H.T)

    for ket, (j1, omega, v1, v2) in enumerate(qn):
        for delta in (-2, -1, 0, 1, 2):
            omega_prime = int(omega + delta)
            if abs(omega_prime) > j2 or abs(omega_prime) > j1max:
                continue
            for j1_prime in range(abs(omega_prime), j1max + 1):
                vibrational_pairs = {(v1_prime, int(v2)) for v1_prime in range(vmax_1 + 1)}
                vibrational_pairs.update((int(v1), v2_prime) for v2_prime in range(vmax_2 + 1))
                for v1_prime, v2_prime in vibrational_pairs:
                    bra = lookup.get((j1_prime, omega_prime, v1_prime, v2_prime))
                    if bra is None:
                        continue
                    ct_1 = data.B[v1_prime, v1] if v2_prime == v2 else 0.0
                    ct_2 = data.C[v2_prime, v2] if v1_prime == v1 else 0.0
                    same_j = j1_prime == j1

                    if delta == 0:
                        coefficient = (j2 * (j2 + 1) - omega**2) / 8.0 + j1 * (j1 + 1) if same_j else 0.0
                        coefficient += (j2 * (j2 + 1) - 3 * omega**2) * angular_matrix("E", int(omega))[j1_prime, j1] / 4.0
                        value = (ct_1 + ct_2) * coefficient
                    elif delta == 1:
                        coefficient = (2 * omega + 1) * (
                            angular_matrix("Gp", int(omega))[j1_prime, j1] - angular_matrix("Dp", int(omega))[j1_prime, j1]
                        )
                        if same_j:
                            coefficient -= 2.0 * lambda_plus(int(j1), int(omega))
                        value = (ct_1 - ct_2) * lambda_plus(j2, int(omega)) * coefficient / 4.0
                    elif delta == -1:
                        coefficient = (2 * omega - 1) * (
                            angular_matrix("Gm", int(omega))[j1_prime, j1] - angular_matrix("Dm", int(omega))[j1_prime, j1]
                        )
                        if same_j:
                            coefficient -= 2.0 * lambda_minus(int(j1), int(omega))
                        value = (ct_1 - ct_2) * lambda_minus(j2, int(omega)) * coefficient / 4.0
                    elif delta == 2:
                        angular = 2.0 * angular_matrix("Fp", int(omega))[j1_prime, j1] - angular_matrix("Hp", int(omega))[j1_prime, j1]
                        value = (ct_1 + ct_2) * lambda_plus(j2, int(omega)) * lambda_plus(j2, int(omega + 1)) * angular / 16.0
                    else:
                        angular = 2.0 * angular_matrix("Fm", int(omega))[j1_prime, j1] - angular_matrix("Hm", int(omega))[j1_prime, j1]
                        value = (ct_1 + ct_2) * lambda_minus(j2, int(omega)) * lambda_minus(j2, int(omega - 1)) * angular / 16.0
                    H[bra, ket] += value

    return np.asarray(0.5 * (H + H.T), dtype=np.float64)


# ----------------------------------------------------------------------------------------
