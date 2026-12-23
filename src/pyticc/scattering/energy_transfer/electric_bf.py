"""Electric-field scattering driver (A+BC & AB+CD)."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from numpy.typing import NDArray

from pyticc.basis.monomer.atom_electric_fs import AtomFSElectricBasis
from pyticc.basis.monomer.diatom_electric_fs import DiatomFSElectricBasis
from pyticc.matrix.interaction.spin_amplitudes import AngularQuadrature
from pyticc.pes.adiabatic import PESWrapper
from pyticc.pes.lambda_pes import LambdaPES
from pyticc.pes.spin_resolved import SpinResolvedPES
from pyticc.scattering.energy_transfer.field_bf import (
    FieldBFVBasis,
    _build_field_hamiltonian,
    _prepare_field_potential,
    _validate_field_cached_grid,
    contract_field_bf_vk,
    extract_field_bf_vk,
    field_vbasis_grid_metrics,
    prepare_field_bf_vbasis,
    resolve_bf_quadrature,
    resolve_field_potential,
    resolve_field_quadrature,
)
from pyticc.scattering.energy_transfer.spin_resolved import (
    _evaluate_raw,
    validate_radial_grid_metadata,
)
from pyticc.scattering.hamiltonian import HamiltonianArray, ScattHamiltonian
from pyticc.scattering.potential import (
    CompressionMode,
    PotentialGrid,
    StoragePath,
)
from pyticc.spin.electric_channel import FSElectricChannelBasis
from pyticc.spin.monomer import SpinMonomerBasis
from pyticc.system import Approx, ScatteringType, ScattSystem

ElectricBFVBasis = FieldBFVBasis
resolve_electric_potential = resolve_field_potential
resolve_electric_quadrature = resolve_field_quadrature
prepare_electric_bf_vbasis = prepare_field_bf_vbasis
contract_electric_bf_vk = contract_field_bf_vk
electric_vbasis_grid_metrics = field_vbasis_grid_metrics
extract_bf_vk = extract_field_bf_vk


def require_electric_system(
    system: ScattSystem,
) -> tuple[FSElectricChannelBasis, SpinMonomerBasis, SpinMonomerBasis, PESWrapper | SpinResolvedPES, ScatteringType]:
    """Validate an A+BC_electric or AB+CD_electric ScattSystem and return its unpacked components."""
    if not isinstance(system.monomer_Y, DiatomFSElectricBasis):
        raise TypeError("Electric-field scattering requires a DiatomFSElectricBasis as monomer_Y")
    if not isinstance(system.basis, FSElectricChannelBasis):
        raise TypeError("Electric-field channels must be prepared by build_ScattSystem")
    basis = system.basis

    if isinstance(system.monomer_X, DiatomFSElectricBasis):
        scattering_type = ScatteringType.DIATOM_DIATOM_ELECTRIC
        if basis.is_atom_diatom:
            raise TypeError("AB+CD_electric system cannot hold an atom-diatom channel basis")
        if basis.monomer_X is not system.monomer_X:
            raise ValueError("System and FSElectricChannelBasis must use the same field-dressed monomer_X object")
        mon_X = system.monomer_X.monomer
    elif isinstance(system.monomer_X, AtomFSElectricBasis):
        scattering_type = ScatteringType.ATOM_DIATOM_ELECTRIC
        if not basis.is_atom_diatom:
            raise TypeError("A+BC_electric system must hold an atom-diatom channel basis")
        if basis.monomer_X is not system.monomer_X or basis.monomer_X.monomer is not system.monomer_X.monomer:
            raise ValueError("System and FSElectricChannelBasis must use the same AtomFSElectricBasis object")
        mon_X = system.monomer_X.monomer
    elif isinstance(system.monomer_X, SpinMonomerBasis) and system.monomer_X.is_atom:
        scattering_type = ScatteringType.ATOM_DIATOM_ELECTRIC
        if not basis.is_atom_diatom:
            raise TypeError("A+BC_electric system must hold an atom-diatom channel basis")
        if basis.monomer_X.monomer is not system.monomer_X:
            raise ValueError("System and FSElectricChannelBasis must use the same field-free atom monomer object")
        mon_X = system.monomer_X
    else:
        raise TypeError("Electric-field scattering requires an atomic SpinMonomerBasis, AtomFSElectricBasis, or DiatomFSElectricBasis for monomer_X")

    label = scattering_type.value
    if basis.monomer_Y is not system.monomer_Y:
        raise ValueError("System and FSElectricChannelBasis must use the same field-dressed monomer_Y object")
    if system.two_M is None or basis.two_M != system.two_M:
        raise ValueError("System and FSElectricChannelBasis must have the same two_M")
    if basis.is_atom_diatom and (system.molecule_exchange != 0 or basis.molecule_exchange != 0):
        raise ValueError(f"{label} does not support molecule_exchange")
    if basis.molecule_exchange != system.molecule_exchange or basis.reflection_symmetry != system.reflection_symmetry:
        raise ValueError("System and FSElectricChannelBasis must have the same molecule_exchange and reflection_symmetry")
    if system.dd_ele_ele_coeff != 0.0:
        raise ValueError(f"{label} does not yet support dd_ele_ele_coeff")
    if system.approx is not Approx.EXACT:
        raise ValueError(f"{label} supports only exact coupled channels")
    if basis.n_channel == 0 and not (basis.molecule_exchange or basis.reflection_symmetry):
        raise ValueError(f"{label} requires at least one retained channel")
    if not isinstance(system.potential, PESWrapper | LambdaPES | SpinResolvedPES):
        raise TypeError(f"{label} requires a PESWrapper, LambdaPES, or SpinResolvedPES")
    mon_Y = system.monomer_Y.monomer
    potential = resolve_electric_potential(system.potential, mon_X, mon_Y)
    return basis, mon_X, mon_Y, potential, scattering_type


def build_electric_hamiltonian(
    system: ScattSystem,
    channels: FSElectricChannelBasis,
    potential: PESWrapper | SpinResolvedPES,
    quadrature: AngularQuadrature,
    *,
    evaluate_raw: Callable[[NDArray[np.float64]], HamiltonianArray],
    potential_grid: PotentialGrid | None = None,
) -> ScattHamiltonian:
    """Build a fixed-M field-dressed SF Hamiltonian from shared BF V^K assembly."""
    return _build_field_hamiltonian(
        system,
        channels,
        potential,
        quadrature,
        evaluate_raw=evaluate_raw,
        potential_grid=potential_grid,
    )


def validate_cached_grid(system: ScattSystem, grid: PotentialGrid, **orders: int) -> None:
    """Require cached electronic axes, PODVR and angular rules to match a fresh preparation."""
    basis, x, y, pes, scattering_type = require_electric_system(system)
    _validate_field_cached_grid(basis, x, y, pes, scattering_type, grid, **orders)


def prepare_potential(
    system: ScattSystem,
    boundaries: Sequence[float],
    half_steps: Sequence[float],
    *,
    n_theta: int = 24,
    n_theta_X: int = 15,
    n_theta_Y: int = 15,
    n_phi: int = 12,
    processes: int = 1,
    storage: StoragePath = None,
    memory_mb: float = 512.0,
    compression: CompressionMode = "fast",
    overwrite: bool = False,
) -> PotentialGrid:
    """Evaluate and cache the raw 2D (A+BC_electric) or 5D (AB+CD_electric) PES grid."""
    basis, mon_X, mon_Y, potential, scattering_type = require_electric_system(system)
    return _prepare_field_potential(
        basis,
        mon_X,
        mon_Y,
        potential,
        scattering_type,
        boundaries,
        half_steps,
        n_theta=n_theta,
        n_theta_X=n_theta_X,
        n_theta_Y=n_theta_Y,
        n_phi=n_phi,
        processes=processes,
        storage=storage,
        memory_mb=memory_mb,
        compression=compression,
        overwrite=overwrite,
    )


def build_hamiltonian(
    system: ScattSystem,
    *,
    n_theta: int = 24,
    n_theta_X: int = 15,
    n_theta_Y: int = 15,
    n_phi: int = 12,
    potential_grid: PotentialGrid | None = None,
) -> ScattHamiltonian:
    """Build the fixed-M field-dressed SF Hamiltonian for A+BC_electric or AB+CD_electric."""
    channels, mon_X, mon_Y, potential, _ = require_electric_system(system)
    quad = resolve_electric_quadrature(
        potential_grid,
        mon_X,
        mon_Y,
        potential,
        n_theta=n_theta,
        n_theta_X=n_theta_X,
        n_theta_Y=n_theta_Y,
        n_phi=n_phi,
        molecule_exchange=channels.molecule_exchange,
    )
    return build_electric_hamiltonian(
        system,
        channels,
        potential,
        quad,
        evaluate_raw=lambda points: _evaluate_raw(
            mon_X,
            mon_Y,
            potential,
            points,
            quad,
            molecule_exchange=channels.molecule_exchange,
        ),
        potential_grid=potential_grid,
    )


__all__ = [
    "ElectricBFVBasis",
    "build_electric_hamiltonian",
    "build_hamiltonian",
    "contract_electric_bf_vk",
    "contract_field_bf_vk",
    "electric_vbasis_grid_metrics",
    "extract_bf_vk",
    "extract_field_bf_vk",
    "field_vbasis_grid_metrics",
    "prepare_electric_bf_vbasis",
    "prepare_field_bf_vbasis",
    "prepare_potential",
    "require_electric_system",
    "resolve_bf_quadrature",
    "resolve_electric_potential",
    "resolve_electric_quadrature",
    "resolve_field_potential",
    "resolve_field_quadrature",
    "validate_radial_grid_metadata",
]
