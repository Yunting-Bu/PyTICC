from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from loguru import logger
from numpy.typing import NDArray

import pyticc.matrix.interaction.atom_diatom as vmat
from pyticc.basis.angle import gauss_legendre_dvr
from pyticc.basis.channel import ChannelBasis
from pyticc.basis.monomer import AtomSpec, DiatomBasis
from pyticc.pes.adiabatic import PESWrapper, get_Vgrid_atom_diatom
from pyticc.scattering.energy_transfer.scalar import scalar_hamiltonian
from pyticc.scattering.hamiltonian import ScattHamiltonian
from pyticc.scattering.potential import (
    CompressionMode,
    PotentialGrid,
    StoragePath,
    _potential_radial_grid,
    _require_type,
    build_potential_grid,
)
from pyticc.system import ScatteringType, ScattSystem

_SCATTERING_TYPE = ScatteringType.ATOM_DIATOM


# ----------------------------------------------------------------------------------------
def prepare_potential(
    system: ScattSystem,
    boundaries: Sequence[float],
    half_steps: Sequence[float],
    *,
    n_theta: int = 16,
    processes: int = 1,
    storage: StoragePath = None,
    memory_mb: float = 512.0,
    compression: CompressionMode = "fast",
    overwrite: bool = False,
) -> PotentialGrid:
    """Evaluate an adiabatic atom-diatom PES on the complete propagation grid.

    Inputs:
        system: ScattSystem - prepared atom-diatom scattering system
        boundaries: Sequence[float] - radial interval boundaries in bohr
        half_steps: Sequence[float] - propagation half-step in each interval
        n_theta: int - retained Jacobi-angle quadrature points
        processes: int - worker processes used for the radial PES batch
        storage: path-like | None - optional single-file chunked archive
        memory_mb: float - target memory for raw radial batches
        compression: str - ``none``, ``fast``, or ``small`` archive mode
        overwrite: bool - atomically replace an existing archive

    Returns:
        potential_grid: PotentialGrid - raw interaction values and quadrature data
    """
    if not isinstance(system.monomer_X, AtomSpec) or not isinstance(system.monomer_Y, DiatomBasis):
        message = "Atom-diatom potential preparation requires AtomSpec and DiatomBasis monomers"
        logger.error(message)
        raise TypeError(message)
    if not isinstance(system.potential, PESWrapper) or not isinstance(system.basis, ChannelBasis):
        message = "Atom-diatom potential preparation requires a scalar PES and prepared channels"
        logger.error(message)
        raise TypeError(message)

    exchange_parity = system.basis.channel_spec.exchange_parity_Y
    exchange_parities = (exchange_parity,) if isinstance(exchange_parity, int) else exchange_parity
    cos_theta, theta_weights = gauss_legendre_dvr(-1.0, 1.0, n_theta, symmetry=all(parity != 0 for parity in exchange_parities))
    theta = np.arccos(cos_theta)
    boundaries_value, half_steps_value, sectors, radial_points = _potential_radial_grid(boundaries, half_steps)
    radial = system.monomer_Y.rovib.grids
    return build_potential_grid(
        boundaries_value,
        half_steps_value,
        sectors,
        radial_points,
        _SCATTERING_TYPE,
        (("r", radial), ("cos_theta", cos_theta)),
        (("theta", theta_weights),),
        lambda batch: get_Vgrid_atom_diatom(system.potential, batch, radial, theta, processes=processes),
        storage=storage,
        memory_mb=memory_mb,
        compression=compression,
        overwrite=overwrite,
    )


# ----------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------
def build_hamiltonian(
    system: ScattSystem,
    *,
    n_theta: int = 16,
    potential_grid: PotentialGrid | None = None,
) -> ScattHamiltonian:
    """Build an adiabatic atom-diatom scattering Hamiltonian.

    Inputs:
        system: ScattSystem - atom-diatom system with a scalar PES
        n_theta: int - retained Jacobi-angle quadrature points
        potential_grid: PotentialGrid | None - optional precomputed raw PES grid

    Returns:
        hamiltonian: ScattHamiltonian - projected body-fixed Hamiltonian
    """
    if not isinstance(system.monomer_X, AtomSpec) or not isinstance(system.monomer_Y, DiatomBasis):
        message = "Atom-diatom Hamiltonian requires AtomSpec as monomer_X and DiatomBasis as monomer_Y"
        logger.error(message)
        raise TypeError(message)
    if not isinstance(system.potential, PESWrapper):
        message = "Adiabatic atom-diatom Hamiltonian requires a PESWrapper"
        logger.error(message)
        raise TypeError(message)
    if system.reduced_mass is None:
        message = "Adiabatic atom-diatom Hamiltonian requires a collision reduced mass"
        logger.error(message)
        raise ValueError(message)
    if not isinstance(system.basis, ChannelBasis):
        message = "Atom-diatom Hamiltonian requires a field-free channel basis prepared by build_ScattSystem"
        logger.error(message)
        raise TypeError(message)

    diatom = system.monomer_Y
    rovib = diatom.rovib
    pes = system.potential
    basis = system.basis
    exchange_parity = basis.channel_spec.exchange_parity_Y
    exchange_parities = (exchange_parity,) if isinstance(exchange_parity, int) else exchange_parity
    if potential_grid is None:
        cos_theta, theta_weights = gauss_legendre_dvr(-1.0, 1.0, n_theta, symmetry=all(parity != 0 for parity in exchange_parities))
    else:
        _require_type(potential_grid, _SCATTERING_TYPE)
        cos_theta = potential_grid.coordinate("cos_theta")
        theta_weights = potential_grid.weight("theta")
    theta = np.arccos(cos_theta)
    V_basis = vmat.prepare(basis, rovib, cos_theta, theta_weights)

    def Vgrid(radial_points: float | Sequence[float] | NDArray[np.float64]) -> NDArray[np.float64]:
        """Evaluate the atom-diatom PES grid."""
        return get_Vgrid_atom_diatom(pes, radial_points, rovib.grids, theta)

    return scalar_hamiltonian(system, basis, V_basis, Vgrid, potential_grid)
