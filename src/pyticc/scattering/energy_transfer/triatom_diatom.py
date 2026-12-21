"""Full-dimensional rovibrationally inelastic triatom-diatom scattering."""

from __future__ import annotations

from collections.abc import Sequence
from math import prod
from typing import cast

import numpy as np
from loguru import logger
from numpy.typing import NDArray

import pyticc.matrix.interaction.triatom_diatom as vmat
from pyticc.basis.angle import gauss_legendre_dvr
from pyticc.basis.channel import ChannelBasis
from pyticc.basis.monomer import DiatomBasis
from pyticc.basis.triatom import TriatomBasis
from pyticc.pes.adiabatic import PESWrapper, get_Vgrid_triatom_diatom
from pyticc.scattering.hamiltonian import ScattHamiltonian
from pyticc.scattering.potential import CompressionMode, PotentialGrid, StoragePath, _potential_radial_grid, _require_type, build_potential_grid
from pyticc.system import ScatteringType, ScattSystem

_SCATTERING_TYPE = ScatteringType.TRIATOM_DIATOM


def _azimuth_grid(order: int, upper: float, symmetry_factor: float = 1.0) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return a midpoint Fourier quadrature on ``(0,upper)``."""
    if not isinstance(order, int) or isinstance(order, bool) or order < 1:
        raise ValueError(f"Azimuth quadrature order must be a positive integer, but got {order!r}")
    nodes = (np.arange(order, dtype=np.float64) + 0.5) * upper / order
    weights = np.full(order, symmetry_factor * upper / order, dtype=np.float64)
    return nodes, weights


def _diatom_exchange_selected(basis: ChannelBasis) -> bool:
    """Return whether the DE channel set fixes a nonzero exchange parity."""
    parity = basis.channel_spec.exchange_parity_Y
    values = (parity,) if isinstance(parity, int) else parity
    return len(values) == 1 and values[0] != 0


def _quadrature(
    triatom: TriatomBasis,
    basis: ChannelBasis,
    n_theta: int | None,
    n_beta_X: int,
    n_gamma_X: int,
    n_alpha_Y: int,
    n_beta_Y: int,
) -> tuple[tuple[NDArray[np.float64], NDArray[np.float64]], ...]:
    """Build the five angular quadratures with available exchange reductions."""
    if n_theta is None:
        if triatom.cos_theta is None or triatom.theta_weights is None:
            raise ValueError("TriatomBasis has no stored bending quadrature; provide n_theta")
        cos_theta, theta_weights = triatom.cos_theta, triatom.theta_weights
    else:
        cos_theta, theta_weights = gauss_legendre_dvr(-1.0, 1.0, n_theta)
    cos_beta_X, beta_X_weights = gauss_legendre_dvr(-1.0, 1.0, n_beta_X)
    cos_beta_Y, beta_Y_weights = gauss_legendre_dvr(-1.0, 1.0, n_beta_Y)

    if triatom.exchange_parity == 0 or triatom.embedding != "bisector_z":
        gamma_X, gamma_X_weights = _azimuth_grid(n_gamma_X, np.pi)
    else:
        gamma_X, gamma_X_weights = _azimuth_grid(n_gamma_X, 0.5 * np.pi, symmetry_factor=2.0)
    if _diatom_exchange_selected(basis):
        alpha_Y, alpha_Y_weights = _azimuth_grid(n_alpha_Y, np.pi, symmetry_factor=2.0)
    else:
        alpha_Y, alpha_Y_weights = _azimuth_grid(n_alpha_Y, 2.0 * np.pi)
    return (
        (cos_theta, theta_weights),
        (cos_beta_X, beta_X_weights),
        (gamma_X, gamma_X_weights),
        (alpha_Y, alpha_Y_weights),
        (cos_beta_Y, beta_Y_weights),
    )


def prepare_potential(
    system: ScattSystem,
    boundaries: Sequence[float],
    half_steps: Sequence[float],
    *,
    n_theta: int | None = None,
    n_beta_X: int = 14,
    n_gamma_X: int = 22,
    n_alpha_Y: int = 22,
    n_beta_Y: int = 14,
    processes: int = 1,
    storage: StoragePath = None,
    memory_mb: float = 512.0,
    compression: CompressionMode = "fast",
    overwrite: bool = False,
) -> PotentialGrid:
    """Evaluate an ``ABC+DE`` interaction on the propagation and 8D quadrature grids.

    Coordinate tensors are generated in bounded tiles. When ``storage`` is
    supplied, radial PES planes are written directly to one chunked ``.ptg``
    archive rather than retaining the complete radial grid in memory.

    Inputs:
        system: ScattSystem - prepared triatom-diatom scattering system
        boundaries: Sequence[float] - propagation interval boundaries in bohr
        half_steps: Sequence[float] - propagation half-step in each interval
        n_theta: int | None - ABC bend order; None reuses the monomer quadrature
        n_beta_X, n_gamma_X: int - ABC external polar and azimuth orders
        n_alpha_Y, n_beta_Y: int - DE azimuth and polar orders
        processes: int - worker processes used for a radial PES batch
        storage: path-like | None - optional chunked potential archive
        memory_mb: float - raw radial-batch memory target
        compression: str - ``none``, ``fast``, or ``small`` archive mode
        overwrite: bool - atomically replace an existing archive

    Returns:
        potential_grid: PotentialGrid - raw 9D interaction values and quadrature data
    """
    if not isinstance(system.monomer_X, TriatomBasis) or not isinstance(system.monomer_Y, DiatomBasis):
        raise TypeError("Triatom-diatom potential preparation requires TriatomBasis X and DiatomBasis Y")
    if not isinstance(system.potential, PESWrapper):
        raise TypeError("Triatom-diatom potential preparation requires a scalar PESWrapper")
    if not isinstance(system.basis, ChannelBasis):
        raise TypeError("Triatom-diatom potential preparation requires channels from build_ScattSystem")
    triatom = system.monomer_X
    diatom = system.monomer_Y
    if triatom.radial_1 is None or triatom.radial_2 is None:
        raise ValueError("Triatom-diatom scattering requires radial PODVR data in TriatomBasis")

    (
        (cos_theta, theta_weights),
        (cos_beta_X, beta_X_weights),
        (gamma_X, gamma_X_weights),
        (
            alpha_Y,
            alpha_Y_weights,
        ),
        (cos_beta_Y, beta_Y_weights),
    ) = _quadrature(
        triatom,
        system.basis,
        n_theta,
        n_beta_X,
        n_gamma_X,
        n_alpha_Y,
        n_beta_Y,
    )
    boundaries_value, half_steps_value, sectors, radial_points = _potential_radial_grid(boundaries, half_steps)
    workspace_memory_mb = max(8.0, min(256.0, memory_mb / 4.0))
    return build_potential_grid(
        boundaries_value,
        half_steps_value,
        sectors,
        radial_points,
        _SCATTERING_TYPE,
        (
            ("r_1", triatom.radial_1.grids),
            ("r_2", triatom.radial_2.grids),
            ("cos_theta", cos_theta),
            ("cos_beta_X", cos_beta_X),
            ("gamma_X", gamma_X),
            ("r_3", diatom.rovib.grids),
            ("alpha_Y", alpha_Y),
            ("cos_beta_Y", cos_beta_Y),
        ),
        (
            ("theta", theta_weights),
            ("beta_X", beta_X_weights),
            ("gamma_X", gamma_X_weights),
            ("alpha_Y", alpha_Y_weights),
            ("beta_Y", beta_Y_weights),
        ),
        lambda batch: get_Vgrid_triatom_diatom(
            system.potential,
            batch,
            triatom.radial_1.grids,
            triatom.radial_2.grids,
            np.arccos(cos_theta),
            np.arccos(cos_beta_X),
            gamma_X,
            diatom.rovib.grids,
            alpha_Y,
            np.arccos(cos_beta_Y),
            processes=processes,
            workspace_memory_mb=workspace_memory_mb,
        ),
        storage=storage,
        memory_mb=memory_mb,
        compression=compression,
        overwrite=overwrite,
    )


def build_hamiltonian(
    system: ScattSystem,
    *,
    n_theta: int | None = None,
    n_beta_X: int = 14,
    n_gamma_X: int = 22,
    n_alpha_Y: int = 22,
    n_beta_Y: int = 14,
    wavefunction_cutoff: float = 1.0e-9,
    contraction_memory_mb: float = 512.0,
    potential_grid: PotentialGrid | None = None,
) -> ScattHamiltonian:
    """Build a streamed full-dimensional triatom-diatom Hamiltonian.

    Inputs:
        system: ScattSystem - prepared ``ABC+DE`` scattering system
        n_theta: int | None - ABC bend order used without a cached grid
        n_beta_X, n_gamma_X: int - ABC external angular orders
        n_alpha_Y, n_beta_Y: int - DE external angular orders
        wavefunction_cutoff: float - non-negative per-channel wavefunction screening threshold
        contraction_memory_mb: float - wavefunction-tile workspace target
        potential_grid: PotentialGrid | None - optional precomputed raw PES grid

    Returns:
        hamiltonian: ScattHamiltonian - projected channel Hamiltonian
    """
    if not isinstance(system.monomer_X, TriatomBasis) or not isinstance(system.monomer_Y, DiatomBasis):
        raise TypeError("Triatom-diatom Hamiltonian requires TriatomBasis X and DiatomBasis Y")
    if not isinstance(system.potential, PESWrapper):
        raise TypeError("Triatom-diatom Hamiltonian requires a scalar PESWrapper")
    if system.reduced_mass is None:
        raise ValueError("Triatom-diatom Hamiltonian requires a collision reduced mass")
    if not isinstance(system.basis, ChannelBasis):
        raise TypeError("Triatom-diatom Hamiltonian requires channels from build_ScattSystem")
    triatom = system.monomer_X
    diatom = system.monomer_Y
    basis = system.basis
    if triatom.radial_1 is None or triatom.radial_2 is None:
        raise ValueError("Triatom-diatom scattering requires radial PODVR data in TriatomBasis")

    if potential_grid is None:
        (
            (cos_theta, theta_weights),
            (cos_beta_X, beta_X_weights),
            (gamma_X, gamma_X_weights),
            (
                alpha_Y,
                alpha_Y_weights,
            ),
            (cos_beta_Y, beta_Y_weights),
        ) = _quadrature(
            triatom,
            basis,
            n_theta,
            n_beta_X,
            n_gamma_X,
            n_alpha_Y,
            n_beta_Y,
        )
    else:
        _require_type(potential_grid, _SCATTERING_TYPE)
        cos_theta = potential_grid.coordinate("cos_theta")
        theta_weights = potential_grid.weight("theta")
        cos_beta_X = potential_grid.coordinate("cos_beta_X")
        beta_X_weights = potential_grid.weight("beta_X")
        gamma_X = potential_grid.coordinate("gamma_X")
        gamma_X_weights = potential_grid.weight("gamma_X")
        alpha_Y = potential_grid.coordinate("alpha_Y")
        alpha_Y_weights = potential_grid.weight("alpha_Y")
        cos_beta_Y = potential_grid.coordinate("cos_beta_Y")
        beta_Y_weights = potential_grid.weight("beta_Y")

    V_basis = vmat.prepare(
        basis,
        triatom,
        diatom,
        cos_theta,
        theta_weights,
        cos_beta_X,
        beta_X_weights,
        gamma_X,
        gamma_X_weights,
        alpha_Y,
        alpha_Y_weights,
        cos_beta_Y,
        beta_Y_weights,
        wavefunction_cutoff=wavefunction_cutoff,
        memory_mb=contraction_memory_mb,
    )
    theta = np.arccos(cos_theta)
    beta_X = np.arccos(cos_beta_X)
    beta_Y = np.arccos(cos_beta_Y)

    def Vgrid(radial_points: float | Sequence[float] | NDArray[np.float64]) -> NDArray[np.float64]:
        """Evaluate or load the raw triatom-diatom PES grid."""
        if potential_grid is not None:
            return cast(NDArray[np.float64], potential_grid.take(radial_points))
        return get_Vgrid_triatom_diatom(
            system.potential,
            radial_points,
            triatom.radial_1.grids,
            triatom.radial_2.grids,
            theta,
            beta_X,
            gamma_X,
            diatom.rovib.grids,
            alpha_Y,
            beta_Y,
            workspace_memory_mb=max(8.0, min(256.0, contraction_memory_mb / 4.0)),
        )

    def Vmat(radial_points: float | NDArray[np.float64]) -> NDArray[np.float64]:
        """Contract the raw PES into the complete channel basis."""
        return vmat.contract(V_basis, Vgrid(radial_points))

    def V_blocks(
        radial_points: NDArray[np.float64],
        channel_blocks: tuple[tuple[int, ...], ...],
    ) -> tuple[NDArray[np.float64], ...]:
        """Contract one shared PES radial batch into selected channel blocks."""
        values = Vgrid(radial_points)
        return vmat.contract_blocks(V_basis, values, channel_blocks)

    logger.info(
        f"Triatom-diatom projection prepared: channels={basis.n_channel}, grid={prod(V_basis.grid_shape)}, "
        f"wavefunction_cutoff={wavefunction_cutoff:.1e}, workspace={contraction_memory_mb:.1f} MiB"
    )
    return ScattHamiltonian(
        basis=basis,
        reduced_mass=system.reduced_mass,
        interaction=Vmat,
        approx=system.approx,
        K_delta=system.K_delta,
        block_interaction=V_blocks,
        potential_grid_size=prod(V_basis.grid_shape),
    )
