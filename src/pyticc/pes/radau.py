from collections.abc import Callable, Sequence
from numbers import Integral
from typing import Literal

import numpy as np
from loguru import logger
from numpy.typing import NDArray

from pyticc.pes.adiabatic import PESWrapper

Embedding = Literal["bisector_z", "bisector_x", "jacobi_z"]
CartesianInteractionPES = Callable[[NDArray[np.float64]], NDArray[np.float64]]


# ----------------------------------------------------------------------------------------
def _grid_energies(values: NDArray[np.float64], n_grid: int, name: str) -> NDArray[np.float64]:
    """Require one real, finite PES value per geometry, including single-point grids."""
    energies = np.asarray(values)
    if energies.shape != (n_grid,):
        raise ValueError(f"{name} returned shape {energies.shape}, expected ({n_grid},)")
    if np.iscomplexobj(energies):
        raise ValueError(f"{name} must return real energies")
    energies = np.asarray(energies, dtype=np.float64)
    if not np.all(np.isfinite(energies)):
        raise ValueError(f"{name} returned non-finite energies")
    return energies


def _coordinates(value: NDArray[np.float64], n_coordinate: int, name: str) -> NDArray[np.float64]:
    coordinates = np.asarray(value)
    if np.iscomplexobj(coordinates):
        message = f"{name} must be real"
        logger.error(message)
        raise ValueError(message)
    coordinates = np.asarray(coordinates, dtype=np.float64)
    if coordinates.ndim != 2 or coordinates.shape[0] != n_coordinate:
        message = f"{name} must have shape ({n_coordinate},n_grid), but got {coordinates.shape}"
        logger.error(message)
        raise ValueError(message)
    if not np.all(np.isfinite(coordinates)):
        message = f"{name} must contain only finite values"
        logger.error(message)
        raise ValueError(message)
    return coordinates


# ----------------------------------------------------------------------------------------
def _masses(value: Sequence[float], count: int = 3) -> tuple[float, ...]:
    masses = tuple(float(mass) for mass in value)
    if len(masses) != count or not all(np.isfinite(mass) and mass > 0.0 for mass in masses):
        message = f"masses must contain {count} finite positive values, but got {value!r}"
        logger.error(message)
        raise ValueError(message)
    return masses


# ----------------------------------------------------------------------------------------
def _rotate_zyz(
    cartesian: NDArray[np.float64],
    alpha: NDArray[np.float64],
    beta: NDArray[np.float64],
    gamma: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Apply active ZYZ Euler rotations to ``(atom,axis,grid)`` coordinates."""
    cos_alpha, sin_alpha = np.cos(alpha), np.sin(alpha)
    cos_beta, sin_beta = np.cos(beta), np.sin(beta)
    cos_gamma, sin_gamma = np.cos(gamma), np.sin(gamma)
    x, y, z = cartesian[:, 0], cartesian[:, 1], cartesian[:, 2]
    x_rotated = (
        (cos_alpha * cos_beta * cos_gamma - sin_alpha * sin_gamma)[None, :] * x
        + (-cos_alpha * cos_beta * sin_gamma - sin_alpha * cos_gamma)[None, :] * y
        + (cos_alpha * sin_beta)[None, :] * z
    )
    y_rotated = (
        (sin_alpha * cos_beta * cos_gamma + cos_alpha * sin_gamma)[None, :] * x
        + (-sin_alpha * cos_beta * sin_gamma + cos_alpha * cos_gamma)[None, :] * y
        + (sin_alpha * sin_beta)[None, :] * z
    )
    z_rotated = (-sin_beta * cos_gamma)[None, :] * x + (sin_beta * sin_gamma)[None, :] * y + cos_beta[None, :] * z
    return np.stack((x_rotated, y_rotated, z_rotated), axis=1)


# ----------------------------------------------------------------------------------------
def jacobi_triatom_cartesian(coordinates: NDArray[np.float64], masses: Sequence[float]) -> NDArray[np.float64]:
    r"""Construct a center-of-mass Jacobi vector-z frame for A-B-C.

    Formula:
        With M=m_A+m_C, R=(0,0,R_AC) from A to C and
        r=r_B*(sin(theta),0,cos(theta)) from the AC center of mass to B,
        d=m_B*r/(M+m_B), X_A=-m_C*R/M-d, X_B=r-d, X_C=m_A*R/M-d.
        Thus y is along R cross r for noncollinear geometries.

    Inputs:
        coordinates: NDArray[np.float64] - (R_AC,r_B,theta), shape (3,n_grid), bohr and radians
        masses: Sequence[float] - positive (m_A,m_B,m_C) in common units

    Returns:
        positions: NDArray[np.float64] - bohr, shape (atom,axis,grid)=(3,3,n_grid)
    """
    R, r, theta = _coordinates(coordinates, 3, "Jacobi coordinates")
    a, b, c = _masses(masses)
    if np.any((R <= 0) | (r <= 0) | (theta < 0) | (theta > np.pi)):
        raise ValueError("Jacobi lengths must be positive and theta in [0,pi]")
    pair = np.zeros((3, R.size))
    pair[2] = R
    third = np.stack((r * np.sin(theta), np.zeros_like(r), r * np.cos(theta)))
    return np.stack((-c / (a + c) * pair, third, a / (a + c) * pair)) - b / (a + b + c) * third


def _triatom_cartesian(q: NDArray[np.float64], masses: Sequence[float], embedding: Embedding) -> NDArray[np.float64]:
    """Dispatch the first three BAST coordinates to their monomer frame."""
    if embedding == "jacobi_z":
        return jacobi_triatom_cartesian(q, masses)
    return radau_triatom_cartesian(q, masses, embedding=embedding)


def radau_triatom_cartesian(
    coordinates: NDArray[np.float64],
    masses: Sequence[float],
    *,
    embedding: Embedding = "bisector_z",
) -> NDArray[np.float64]:
    r"""
    Convert triatomic Radau coordinates to the selected Radau MF frame.

    The returned origin is the ABC center of mass. The Radau canonical point F
    is generally not the center of mass and is not returned. Atom order is
    ``(A,B,C)`` and Cartesian-axis order is ``(x,y,z)``.

    Formula:
        Let ``q = (r_1,r_2,theta)`` and ``M = m_A + m_B + m_C``. With F as a
        temporary origin, define for bisector-z

        \vec r_1 = r_1 (sin(theta/2), 0, -cos(theta/2)),
        \vec r_2 = r_2 (-sin(theta/2), 0, -cos(theta/2)),

        \vec E = (m_A \vec r_1 + m_C \vec r_2)/(m_A+m_C),
        \vec B_F = [1-sqrt(M/m_B)] \vec E.

        The atom positions relative to F are ``A_F = r_1``, ``B_F`` above,
        and ``C_F = r_2``. Their center of mass is

        \vec O_F = (m_A \vec A_F + m_B \vec B_F + m_C \vec C_F)/M,

        For bisector-x rotate (x,y,z) to (z,y,-x) before centering.
        The returned coordinates are ``X_O = X_F - O_F``. The z embedding
        obeys the corrected 2+3 definition

        z_MF || -(r_1 \vec r_2 + r_2 \vec r_1),
        y_MF || \vec r_1 x \vec r_2.

        All lengths and masses may use any internally consistent units. Angles
        are in radians. For ``n_grid`` geometries the return indexing is
        ``cartesian[atom,axis,grid]`` with shape ``(3,3,n_grid)``.

    Inputs:
        coordinates: NDArray[np.float64] - Radau coordinates ordered as
            ``(r_1,r_2,theta)``, shape ``(3,n_grid)``
        embedding: Embedding - frame matching the triatomic basis
        masses: Sequence[float] - masses ``(m_A,m_B,m_C)`` in units consistent
            with the caller

    Returns:
        cartesian: NDArray[np.float64] - center-of-mass Cartesian coordinates
            ordered as atoms ``(A,B,C)``, shape ``(3,3,n_grid)``
    """
    q = _coordinates(coordinates, 3, "Radau coordinates")
    mass_A, mass_B, mass_C = _masses(masses)
    r_1, r_2, theta = q
    if np.any(r_1 <= 0.0) or np.any(r_2 <= 0.0):
        message = "Radau lengths r_1 and r_2 must be positive"
        logger.error(message)
        raise ValueError(message)
    if np.any(theta < 0.0) or np.any(theta > np.pi):
        message = "Radau angle theta must lie in [0,pi]"
        logger.error(message)
        raise ValueError(message)

    half_theta = 0.5 * theta
    zeros = np.zeros_like(theta)
    atom_A = np.stack((r_1 * np.sin(half_theta), zeros, -r_1 * np.cos(half_theta)))
    atom_C = np.stack((-r_2 * np.sin(half_theta), zeros, -r_2 * np.cos(half_theta)))

    if embedding == "bisector_x":
        atom_A = np.stack((atom_A[2], zeros, -atom_A[0]))
        atom_C = np.stack((atom_C[2], zeros, -atom_C[0]))
    elif embedding != "bisector_z":
        raise ValueError(f"Unknown Radau embedding {embedding!r}")

    mass_AC = mass_A + mass_C
    mass_ABC = mass_AC + mass_B
    center_AC = (mass_A * atom_A + mass_C * atom_C) / mass_AC
    atom_B = (1.0 - np.sqrt(mass_ABC / mass_B)) * center_AC
    center_ABC = (mass_A * atom_A + mass_B * atom_B + mass_C * atom_C) / mass_ABC
    return np.asarray(np.stack((atom_A - center_ABC, atom_B - center_ABC, atom_C - center_ABC)), dtype=np.float64)


# ----------------------------------------------------------------------------------------
def atom_triatom_cartesian(
    R: float,
    coordinates: NDArray[np.float64],
    masses: Sequence[float],
    *,
    embedding: Embedding = "bisector_z",
) -> NDArray[np.float64]:
    r"""
    Convert 1+3 BAST coordinates to DF Cartesian atom positions.

    The first three rows are Radau lengths and their angle for either bisector.
    For jacobi_z they are (R_AC, r_B, theta). R is always the separate
    intermolecular distance. Lengths are in bohr and angles in radians.

    Formula:
        The input is ``Q = (r_1,r_2,theta_1,theta_2,phi)``. First construct
        ``X_MF`` for atoms ABC in the selected frame. The active
        MF rotation is

        X_DF = R_y(theta_2) R_z(phi) X_MF,

        where column-vector rotation matrices are

        R_z(phi) = [[cos(phi),-sin(phi),0],
                    [sin(phi), cos(phi),0],
                    [0,        0,       1]],

        R_y(beta) = [[ cos(beta),0,sin(beta)],
                     [0,         1,0],
                     [-sin(beta),0,cos(beta)]].

        Thus ``theta_2`` is the polar angle between ``z_MF`` and the
        intermolecular ``z_DF`` axis, while ``phi`` rotates the triatomic plane
        about ``z_MF``. The triatomic center of mass is the DF origin and atom D
        is at ``(0,0,R)``. Angles are in radians. The return indexing is
        ``cartesian[atom,axis,grid]`` in atom order ``(A,B,C,D)``.

    Inputs:
        R: float - distance from the ABC center of mass to atom D
        coordinates: NDArray[np.float64] - BAST coordinates ordered as
            ``(r_1,r_2,theta_1,theta_2,phi)``, shape ``(5,n_grid)``
        embedding: Embedding - frame matching the triatomic basis
        masses: Sequence[float] - masses ``(m_A,m_B,m_C)`` in units consistent
            with the caller

    Returns:
        cartesian: NDArray[np.float64] - DF Cartesian positions ordered as
            atoms ``(A,B,C,D)``, shape ``(4,3,n_grid)``
    """
    q = _coordinates(coordinates, 5, "Atom-triatom BAST coordinates")
    separation = float(R)
    if not np.isfinite(separation) or separation <= 0.0:
        message = f"R must be finite and positive, but got {R!r}"
        logger.error(message)
        raise ValueError(message)
    theta_2 = q[3]
    if np.any(theta_2 < 0.0) or np.any(theta_2 > np.pi):
        message = "External polar angle theta_2 must lie in [0,pi]"
        logger.error(message)
        raise ValueError(message)

    monomer = _triatom_cartesian(q[:3], masses, embedding=embedding)
    triatom = _rotate_zyz(monomer, np.zeros_like(theta_2), theta_2, q[4])

    atom_D = np.zeros((1, 3, q.shape[1]), dtype=np.float64)
    atom_D[:, 2, :] = separation
    return np.asarray(np.concatenate((triatom, atom_D), axis=0), dtype=np.float64)


# ----------------------------------------------------------------------------------------
def bast_to_cartesian(
    R: float,
    coordinates: NDArray[np.float64],
    masses: Sequence[float],
    *,
    embedding: Embedding = "bisector_z",
) -> NDArray[np.float64]:
    r"""Convert full-dimensional ``ABC+DE`` BAST coordinates to the DF frame.

    The redundant Euler angles are fixed as ``alpha_X=0`` and ``gamma_Y=0``.
    The first three rows are Radau lengths and their angle for either bisector,
    or (R_AC, r_B, theta) for jacobi_z. Lengths are in bohr and angles in radians.
    The ABC center of mass is the DF origin and the DE center of mass is
    ``(0,0,R)``. Atom and Cartesian-axis orders are respectively
    ``(A,B,C,D,E)`` and ``(x,y,z)``.

    Formula:
        For

        ``Q=(r_1,r_2,theta,beta_X,gamma_X,r_3,alpha_Y,beta_Y)``,

        first construct the selected ABC coordinates
        ``X_MF`` in the chosen embedding, then apply the active
        Euler rotation

        ``X_DF = R_z(0) R_y(beta_X) R_z(gamma_X) X_MF``.

        In the DE monomer frame, with ``M_Y=m_D+m_E``,

        ``D_MF=(0,0,-m_E*r_3/M_Y)``,
        ``E_MF=(0,0, m_D*r_3/M_Y)``.

        Apply ``R_z(alpha_Y) R_y(beta_Y) R_z(0)`` to both atoms and add
        ``(0,0,R)``. The active ZYZ matrix has elements

        ``[[ca*cb*cg-sa*sg, -ca*cb*sg-sa*cg, ca*sb],``
        `` [sa*cb*cg+ca*sg, -sa*cb*sg+ca*cg, sa*sb],``
        `` [-sb*cg,           sb*sg,          cb   ]]``.

        All distances are in bohr, angles in radians, and masses in any common
        unit. For ``n_grid`` geometries, the output is indexed as
        ``cartesian[atom,axis,grid]`` with shape ``(5,3,n_grid)``.

    Inputs:
        R: float - ABC-to-DE center-of-mass separation in bohr
        coordinates: NDArray[np.float64] - BAST internal coordinates ordered as
            ``(r_1,r_2,theta,beta_X,gamma_X,r_3,alpha_Y,beta_Y)``,
            shape ``(8,n_grid)``
        embedding: Embedding - frame matching the triatomic basis
        masses: Sequence[float] - atomic masses ``(m_A,m_B,m_C,m_D,m_E)``

    Returns:
        cartesian: NDArray[np.float64] - DF positions of ``(A,B,C,D,E)``,
            shape ``(5,3,n_grid)``
    """
    q = _coordinates(coordinates, 8, "Triatom-diatom BAST coordinates")
    separation = float(R)
    if not np.isfinite(separation) or separation <= 0.0:
        message = f"R must be finite and positive, but got {R!r}"
        logger.error(message)
        raise ValueError(message)
    beta_X, beta_Y = q[3], q[7]
    if np.any(beta_X < 0.0) or np.any(beta_X > np.pi):
        message = "Triatom polar angle beta_X must lie in [0,pi]"
        logger.error(message)
        raise ValueError(message)
    if np.any(beta_Y < 0.0) or np.any(beta_Y > np.pi):
        message = "Diatom polar angle beta_Y must lie in [0,pi]"
        logger.error(message)
        raise ValueError(message)
    if np.any(q[5] <= 0.0):
        message = "Diatom bond length r_3 must be positive"
        logger.error(message)
        raise ValueError(message)

    mass_A, mass_B, mass_C, mass_D, mass_E = _masses(masses, 5)
    triatom_mf = _triatom_cartesian(q[:3], (mass_A, mass_B, mass_C), embedding=embedding)
    triatom_df = _rotate_zyz(triatom_mf, np.zeros_like(beta_X), beta_X, q[4])

    mass_DE = mass_D + mass_E
    diatom_mf = np.zeros((2, 3, q.shape[1]), dtype=np.float64)
    diatom_mf[0, 2] = -mass_E * q[5] / mass_DE
    diatom_mf[1, 2] = mass_D * q[5] / mass_DE
    diatom_df = _rotate_zyz(diatom_mf, q[6], beta_Y, np.zeros_like(beta_Y))
    diatom_df[:, 2] += separation
    return np.asarray(np.concatenate((triatom_df, diatom_df), axis=0), dtype=np.float64)


# ----------------------------------------------------------------------------------------
def as_triatom_diatom_cartesian_pes(
    cartesian_interaction: CartesianInteractionPES,
    masses: Sequence[float],
    *,
    embedding: Embedding = "bisector_z",
    atom_order: Sequence[int] = (0, 1, 2, 3, 4),
    energy_scale: float = 1.0,
) -> PESWrapper:
    r"""Adapt a batched Cartesian five-atom PES to the ``ABC+DE`` BAST API.

    The wrapper accepts R and an (8,n_grid) internal coordinate array.
    For jacobi_z the first three rows are (R_AC, r_B, theta).
    The Cartesian callback is evaluated one radial separation at a time. This
    bounds its coordinate workspace by ``15*n_grid`` floating-point values and
    avoids materializing coordinates for every radial point simultaneously.

    Formula:
        Let ``X_DF(R,q)`` be the Cartesian geometry returned by
        :func:`bast_to_cartesian`, where

        ``q=(r_1,r_2,theta,beta_X,gamma_X,r_3,alpha_Y,beta_Y)``.

        For the atom permutation ``P`` and energy conversion factor ``s``, the
        adapted interaction is

        ``V(R,q_g) = s * V_cartesian(P X_DF(R,q_g))``,

        for grid index ``g=0,...,n_grid-1``. The Cartesian callback receives
        ``cartesian[atom,axis,grid]`` with shape ``(5,3,n_grid)`` and must return
        interaction energies with shape ``(n_grid,)``. Its output energy unit,
        multiplied by ``energy_scale``, must be Hartree.

    Inputs:
        cartesian_interaction: CartesianInteractionPES - batched Cartesian PES
        embedding: Embedding - frame matching the triatomic basis
        masses: Sequence[float] - atomic masses ``(m_A,m_B,m_C,m_D,m_E)``
        atom_order: Sequence[int] - permutation selecting the callback's atom
            order from PyTICC order ``(A,B,C,D,E)``
        energy_scale: float - callback-energy to Hartree conversion factor

    Returns:
        pes: PESWrapper - interaction PES accepting PyTICC ``ABC+DE`` coordinates
    """
    atomic_masses = _masses(masses, 5)
    requested_order = tuple(atom_order)
    if len(requested_order) != 5 or any(isinstance(index, bool) or not isinstance(index, Integral) for index in requested_order):
        message = f"atom_order must be an integer permutation of (0,1,2,3,4), but got {atom_order!r}"
        logger.error(message)
        raise ValueError(message)
    permutation = tuple(int(index) for index in requested_order)
    if set(permutation) != set(range(5)):
        message = f"atom_order must be a permutation of (0,1,2,3,4), but got {atom_order!r}"
        logger.error(message)
        raise ValueError(message)
    scale = float(energy_scale)
    if not np.isfinite(scale) or scale == 0.0:
        message = f"energy_scale must be finite and nonzero, but got {energy_scale!r}"
        logger.error(message)
        raise ValueError(message)
    permutation_indices = np.asarray(permutation)

    def interaction(R: float, coordinates: NDArray[np.float64]) -> NDArray[np.float64]:
        """Evaluate one radial separation and return shape ``(n_grid,)``."""
        cartesian = bast_to_cartesian(R, coordinates, atomic_masses, embedding=embedding)
        callback_coordinates = np.asfortranarray(cartesian[permutation_indices])
        return scale * _grid_energies(cartesian_interaction(callback_coordinates), cartesian.shape[2], "Cartesian interaction")

    def interaction_many(R: NDArray[np.float64], coordinates: NDArray[np.float64]) -> NDArray[np.float64]:
        """Evaluate radial points sequentially with a bounded Cartesian workspace."""
        radial_points = np.asarray(R, dtype=np.float64)
        if radial_points.ndim != 1:
            message = f"R must have shape (n_R,), but got {radial_points.shape}"
            logger.error(message)
            raise ValueError(message)
        if radial_points.size == 0:
            return np.empty((0, coordinates.shape[1]), dtype=np.float64)
        return np.stack([interaction(float(separation), coordinates) for separation in radial_points])

    return PESWrapper(interaction=interaction, interaction_many=interaction_many)


# ----------------------------------------------------------------------------------------
