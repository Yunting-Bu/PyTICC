"""Static magnetic-field scattering driver sharing the mixed-representation BF engine."""

from __future__ import annotations

from collections.abc import Sequence

from pyticc.basis.monomer.spin_magnetic import SpinMagneticMonomerBasis
from pyticc.pes.adiabatic import PESWrapper
from pyticc.pes.lambda_pes import LambdaPES
from pyticc.pes.spin_resolved import SpinResolvedPES
from pyticc.scattering.energy_transfer.field_bf import (
    FieldBFVBasis,
    _build_field_hamiltonian,
    _prepare_field_potential,
    _validate_field_cached_grid,
    contract_field_bf_vk,
    prepare_field_bf_vbasis,
    resolve_field_potential,
    resolve_field_quadrature,
)
from pyticc.scattering.energy_transfer.spin_resolved import _evaluate_raw
from pyticc.scattering.hamiltonian import ScattHamiltonian
from pyticc.scattering.potential import CompressionMode, PotentialGrid, StoragePath
from pyticc.spin.magnetic_channel import SpinMagneticChannelBasis
from pyticc.spin.monomer import SpinMonomerBasis
from pyticc.system import Approx, ScatteringType, ScattSystem

MagneticBFVBasis = FieldBFVBasis
prepare_magnetic_bf_vbasis = prepare_field_bf_vbasis
contract_magnetic_bf_vk = contract_field_bf_vk


def require_magnetic_system(
    system: ScattSystem,
) -> tuple[SpinMagneticChannelBasis, SpinMonomerBasis, SpinMonomerBasis, PESWrapper | SpinResolvedPES, ScatteringType]:
    """Validate an A+BC_magnetic or AB+CD_magnetic ScattSystem and unpack its components."""
    if not isinstance(system.monomer_X, SpinMagneticMonomerBasis) or not isinstance(system.monomer_Y, SpinMagneticMonomerBasis):
        raise TypeError("Magnetic-field scattering requires two SpinMagneticMonomerBasis monomers")
    if not isinstance(system.basis, SpinMagneticChannelBasis):
        raise TypeError("Magnetic-field channels must be prepared by build_ScattSystem")
    basis = system.basis
    if basis.monomer_X is not system.monomer_X or basis.monomer_Y is not system.monomer_Y:
        raise ValueError("System and SpinMagneticChannelBasis must use the same field-dressed monomer objects")
    if system.monomer_X.is_atom:
        scattering_type = ScatteringType.ATOM_DIATOM_MAGNETIC
        if not basis.is_atom_diatom:
            raise TypeError("A+BC_magnetic system must hold an atom-diatom channel basis")
    elif system.monomer_X.is_diatom:
        scattering_type = ScatteringType.DIATOM_DIATOM_MAGNETIC
        if basis.is_atom_diatom:
            raise TypeError("AB+CD_magnetic system must hold a diatom-diatom channel basis")
    else:
        raise TypeError("monomer_X must be an atomic or diatomic SpinMagneticMonomerBasis")
    if system.two_M is None or basis.two_M != system.two_M:
        raise ValueError("System and SpinMagneticChannelBasis must have the same two_M")
    if system.system_parity is None or basis.system_parity != system.system_parity:
        raise ValueError("System and SpinMagneticChannelBasis must have the same system_parity")
    if basis.is_atom_diatom and (system.molecule_exchange != 0 or basis.molecule_exchange != 0):
        raise ValueError("A+BC_magnetic does not support molecule_exchange")
    if basis.molecule_exchange != system.molecule_exchange:
        raise ValueError("System and SpinMagneticChannelBasis must have the same molecule_exchange")
    if system.reflection_symmetry != 0:
        raise ValueError("Magnetic-field scattering does not support reflection_symmetry")
    if system.dd_ele_ele_coeff != 0.0:
        raise ValueError(f"{scattering_type.value} does not yet support dd_ele_ele_coeff")
    if system.approx is not Approx.EXACT:
        raise ValueError(f"{scattering_type.value} supports only exact coupled channels")
    if basis.n_channel == 0 and not basis.molecule_exchange:
        raise ValueError(f"{scattering_type.value} requires at least one retained channel")
    if not isinstance(system.potential, PESWrapper | LambdaPES | SpinResolvedPES):
        raise TypeError(f"{scattering_type.value} requires a PESWrapper, LambdaPES, or SpinResolvedPES")
    mon_X = system.monomer_X.monomer
    mon_Y = system.monomer_Y.monomer
    potential = resolve_field_potential(system.potential, mon_X, mon_Y)
    return basis, mon_X, mon_Y, potential, scattering_type


def validate_cached_grid(system: ScattSystem, grid: PotentialGrid, **orders: int) -> None:
    """Require cached axes, PODVR grids, and quadrature rules to match a fresh preparation."""
    basis, mon_X, mon_Y, potential, scattering_type = require_magnetic_system(system)
    _validate_field_cached_grid(basis, mon_X, mon_Y, potential, scattering_type, grid, **orders)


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
    """Evaluate and cache the raw 2D (A+BC_magnetic) or 5D (AB+CD_magnetic) PES grid."""
    basis, mon_X, mon_Y, potential, scattering_type = require_magnetic_system(system)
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
    """Build the fixed-(M, P) field-dressed SF Hamiltonian for magnetic-field scattering."""
    channels, mon_X, mon_Y, potential, scattering_type = require_magnetic_system(system)
    quad = resolve_field_quadrature(
        potential_grid,
        mon_X,
        mon_Y,
        potential,
        n_theta=n_theta,
        n_theta_X=n_theta_X,
        n_theta_Y=n_theta_Y,
        n_phi=n_phi,
        molecule_exchange=channels.molecule_exchange,
        expected_type=scattering_type,
    )
    return _build_field_hamiltonian(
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
    "MagneticBFVBasis",
    "build_hamiltonian",
    "contract_magnetic_bf_vk",
    "prepare_magnetic_bf_vbasis",
    "prepare_potential",
    "require_magnetic_system",
    "validate_cached_grid",
]
