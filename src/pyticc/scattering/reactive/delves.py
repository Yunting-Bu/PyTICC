from dataclasses import dataclass

import numpy as np
from loguru import logger
from numpy.typing import NDArray
from scipy.sparse import csr_matrix

from pyticc.basis.delves import DelvesBasis
from pyticc.basis.monomer.delves import DelvesMonomer
from pyticc.matrix.delves.overlap import get_sector_transform_delves
from pyticc.matrix.delves.surface import get_delves_reference_basis, get_surface_matrices_delves, solve_surface_delves
from pyticc.pes.total import TotalPES
from pyticc.system import ScattSystem


# ----------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class DelvesSurface:
    r"""
    Orthonormal adiabatic surface representation at one hyperradius.

    Formula:
        For a prepared ABC channel basis, finite-rho reference functions form
        the matrix ``B(rho)``. Channel matrices are integrated directly and
        the generalized eigenproblem is

        [B^T H B] c = [B^T S B] c diag(epsilon),

        C = B c,  C^T S C = I.

    Members:
        rho: float - surface hyperradius in bohr
        energies: NDArray[np.float64] - adiabatic surface energies in Hartree,
            shape ``(n_surface,)``
        coefficients: NDArray[np.float64] - primitive-to-surface coefficients,
            shape ``(n_primitive,n_surface)``
        overlap_eigenvalues: NDArray[np.float64] - reference-channel overlap
            eigenvalues before canonical truncation, shape ``(n_reference,)``
        reference_coefficients: NDArray[np.float64] | None - block-sparse
            reference expansion B, shape (n_primitive,n_reference), retained
            for efficient directed sector overlaps
    """

    rho: float
    energies: NDArray[np.float64]
    coefficients: NDArray[np.float64]
    overlap_eigenvalues: NDArray[np.float64]
    reference_coefficients: NDArray[np.float64] | None = None


# ----------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class DelvesHamiltonian:
    r"""
    Reactive Delves Hamiltonian in a rho-dependent adiabatic surface basis.

    This object occupies the same architectural layer as ``ScattHamiltonian``.
    A conventional scattering Hamiltonian owns one fixed channel basis and
    evaluates ``H(R)`` directly. A Delves Hamiltonian keeps fixed channel labels
    but rebuilds their ABC ``sbasis(mode=0)`` representatives at every requested
    hyperradius, solves a generalized surface problem, and supplies the overlap
    transformation between two such surface representations.

    Formula:
        At hyperradius ``rho``,

        H(rho) C(rho) = S(rho) C(rho) diag(epsilon(rho)),

        C(rho)^T S(rho) C(rho) = I.

        For surfaces p and q, with directed primitive overlap
        ``P(rho_p,rho_q)``, the sector transformation is

        T_pq = C_p^T P(rho_p,rho_q) C_q.

    Members:
        basis: DelvesBasis - prepared channels and automatically resolved
            primitive Delves support
        total_potential: TotalPES - scalar total three-body PES in bohr and
            Hartree
        overlap_cut: float - canonical channel-overlap eigenvalue cutoff
        energy_zero: float - native-PES energy subtracted from the total
            potential, in Hartree; zero means the native PES convention
    """

    basis: DelvesBasis
    total_potential: TotalPES
    overlap_cut: float = 1.0e-4
    energy_zero: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.basis, DelvesBasis):
            message = "DelvesHamiltonian requires a DelvesBasis"
            logger.error(message)
            raise TypeError(message)
        if not isinstance(self.total_potential, TotalPES):
            message = "DelvesHamiltonian requires a TotalPES"
            logger.error(message)
            raise TypeError(message)
        if not np.isfinite(self.energy_zero):
            message = f"energy_zero must be finite, but got {self.energy_zero}"
            logger.error(message)
            raise ValueError(message)
        if not np.isfinite(self.overlap_cut) or self.overlap_cut <= 0.0:
            message = f"overlap_cut must be finite and positive, but got {self.overlap_cut}"
            logger.error(message)
            raise ValueError(message)

    def surface(self, rho: float) -> DelvesSurface:
        r"""
        Solve the adiabatic surface eigenproblem at one hyperradius.

        Formula:
            Let ``B(rho)`` be the primitive-to-reference coefficient matrix.
            Channel-space integrals directly evaluate B^T H B and B^T S B
            without allocating primitive H or S. Orthogonalization gives

            [B^T H B] c = [B^T S B] c diag(epsilon),

            C = B c,  C^T S C = I,

            retaining only reference-overlap eigenvalues greater than
            ``self.overlap_cut``.

        Inputs:
            rho: float - positive hyperradius in bohr
        Returns:
            surface: DelvesSurface - energies, coefficients, and overlap
                spectrum at the requested hyperradius
        """
        reference_coefficients = None
        if self.basis.n_channel:
            reference_coefficients, reference_energies = get_delves_reference_basis(
                self.basis,
                self.total_potential,
                rho,
                asymptotic=False,
            )
            channel_H, channel_S = get_surface_matrices_delves(
                self.basis,
                self.total_potential,
                rho,
                coefficients=reference_coefficients,
                reference_energies=reference_energies,
            )
            energies, contraction, overlap_eigenvalues = solve_surface_delves(
                channel_H,
                channel_S,
                overlap_cut=self.overlap_cut,
            )
            coefficients = np.asarray(csr_matrix(reference_coefficients) @ contraction)
        else:
            primitive_H, primitive_S = get_surface_matrices_delves(self.basis, self.total_potential, rho)
            energies, coefficients, overlap_eigenvalues = solve_surface_delves(
                primitive_H,
                primitive_S,
                overlap_cut=self.overlap_cut,
            )
        return DelvesSurface(
            rho=float(rho),
            energies=energies,
            coefficients=coefficients,
            overlap_eigenvalues=overlap_eigenvalues,
            reference_coefficients=reference_coefficients,
        )

    def transform(self, surface_a: DelvesSurface, surface_b: DelvesSurface) -> NDArray[np.float64]:
        r"""
        Construct the directed overlap between two surface representations.

        Formula:
            For primitive overlap ``P(rho_a,rho_b)``,

            T_ab = C_a^T P(rho_a,rho_b) C_b.

        Inputs:
            surface_a: DelvesSurface - source surface representation
            surface_b: DelvesSurface - target surface representation

        Returns:
            transform: NDArray[np.float64] - source-to-target overlap matrix,
                shape ``(n_surface_a,n_surface_b)``
        """
        if surface_a.reference_coefficients is not None and surface_b.reference_coefficients is not None:
            return get_sector_transform_delves(
                self.basis,
                surface_a.rho,
                surface_a.coefficients,
                surface_b.rho,
                surface_b.coefficients,
                reference_a=surface_a.reference_coefficients,
                reference_b=surface_b.reference_coefficients,
            )
        return get_sector_transform_delves(
            self.basis,
            surface_a.rho,
            surface_a.coefficients,
            surface_b.rho,
            surface_b.coefficients,
        )


# ----------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------
def build_hamiltonian(
    system: ScattSystem,
    *,
    overlap_cut: float = 1.0e-4,
) -> DelvesHamiltonian:
    """
    Build a Delves Hamiltonian from a reactive scattering system.

    Inputs:
        system: ScattSystem - system containing a prepared Delves monomer,
            channel basis, and native total PES
        overlap_cut: float - canonical channel-overlap eigenvalue cutoff

    Returns:
        hamiltonian: DelvesHamiltonian - reactive Hamiltonian accepted by the
            common ``solve`` entry point
    """
    if not isinstance(system.monomer_X, DelvesMonomer) or system.monomer_Y is not None:
        message = "Delves Hamiltonian requires a reactive system with one prepared Delves monomer"
        logger.error(message)
        raise TypeError(message)
    if not isinstance(system.basis, DelvesBasis):
        message = "Delves Hamiltonian requires channels prepared by build_ScattSystem"
        logger.error(message)
        raise TypeError(message)
    if not isinstance(system.total_potential, TotalPES):
        message = "Delves Hamiltonian requires a TotalPES"
        logger.error(message)
        raise TypeError(message)

    basis = system.basis
    native_total_potential = system.total_potential
    total_potential = native_total_potential
    if basis.energy_zero != 0.0:
        total_potential = TotalPES(lambda bonds: native_total_potential(bonds) - basis.energy_zero)
    return DelvesHamiltonian(
        basis=basis,
        total_potential=total_potential,
        energy_zero=basis.energy_zero,
        overlap_cut=overlap_cut,
    )


# ----------------------------------------------------------------------------------------
