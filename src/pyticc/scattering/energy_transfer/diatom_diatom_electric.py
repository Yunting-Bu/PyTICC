"""Reusable BF V^K preparation and contraction for field-dressed 2+2 scattering."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import prod
from typing import cast

import jax
import numpy as np
from numpy.typing import NDArray

from pyticc._typing import JaxDevice
from pyticc.basis.angle import gauss_legendre_dvr
from pyticc.basis.monomer.diatom_electric_fs import DiatomFSElectricBasis
from pyticc.matrix.interaction.spin_amplitudes import AngularQuadrature
from pyticc.matrix.interaction.spin_kernels import (
    SpinVBasis,
    SpinVBasisByKDevice,
    contract_spin_vbasis_by_K,
    contract_spin_vbasis_by_K_device,
    device_spin_vbasis_by_K,
    prepare_spin_vbasis,
)
from pyticc.pes.adiabatic import PESWrapper
from pyticc.pes.lambda_pes import LambdaPES
from pyticc.pes.molecule_exchange import validate_exchange_quadrature
from pyticc.pes.spin_resolved import SpinResolvedPES, as_spin_resolved_pes
from pyticc.scattering.energy_transfer.spin_resolved import (
    _build_quadrature,
    _evaluate_raw,
    _grid_metadata,
    _quadrature_from_potential_grid,
)
from pyticc.scattering.hamiltonian import ScattHamiltonian
from pyticc.scattering.potential import CompressionMode, PotentialGrid, StoragePath, _potential_radial_grid, _require_type, build_potential_grid
from pyticc.spin.channel import SpinChannel, SpinChannelBasis
from pyticc.spin.electric_channel import FSElectricChannelBasis
from pyticc.spin.electric_transform import (
    ALabel,
    BFVKMatrices,
    ElectricTransformBasis,
    ElectricTransformDevice,
    assemble_dressed_potential,
    assemble_dressed_potential_device,
    build_electric_transform,
    device_electric_transform,
)
from pyticc.spin.monomer import SpinMonomerBasis
from pyticc.system import Approx, ScatteringType, ScattSystem


@dataclass(frozen=True)
class ElectricBFVBasis:
    """Prepared J/M/P-independent BF V^K contraction basis for one or more transforms."""

    a_labels: tuple[ALabel, ...]
    two_K: tuple[int, ...]
    k_slices: dict[int, slice]
    a_indices_by_K: dict[int, NDArray[np.intp]]
    quadrature: AngularQuadrature
    vbasis: SpinVBasis


def prepare_electric_bf_vbasis(
    transform: ElectricTransformBasis | Sequence[ElectricTransformBasis],
    potential: PESWrapper | LambdaPES | SpinResolvedPES,
    *,
    quadrature: AngularQuadrature | None = None,
    n_theta_X: int = 15,
    n_theta_Y: int = 15,
    n_phi: int = 12,
    phi_full: bool = False,
) -> ElectricBFVBasis:
    r"""
    Prepare a minimal, J/M/P-independent SpinVBasis covering every needed (two_K, a).

    Formula:
        Because ``build_channel_amplitudes`` and ``contract_spin_vbasis`` depend
        only on each channel's ``(block_X, tau_X, block_Y, tau_Y, two_fXY, two_K)``
        and block-diagonalize strictly by ``two_K``, one minimal ``SpinChannelBasis``
        covers the unique ``(two_K, a)`` pairs from ``transform.bf``. Each helicity
        can be contracted separately against the same raw PES batch.
    """
    transforms = (transform,) if isinstance(transform, ElectricTransformBasis) else tuple(transform)
    if not transforms:
        raise ValueError("At least one electric transform is required")
    monomer_X, monomer_Y = transforms[0].monomer_X, transforms[0].monomer_Y
    if not isinstance(monomer_X, SpinMonomerBasis) or not isinstance(monomer_Y, SpinMonomerBasis):
        raise TypeError("BF V^K preparation requires two SpinMonomerBasis monomers")
    for item in transforms[1:]:
        if item.monomer_X is not monomer_X or item.monomer_Y is not monomer_Y:
            raise ValueError("All electric transforms must use the same field-free monomer objects")
    resolved = as_spin_resolved_pes(potential, monomer_X, monomer_Y) if isinstance(potential, LambdaPES) else potential

    if quadrature is not None:
        quad = quadrature
    elif phi_full:
        cos_X, w_X = gauss_legendre_dvr(-1.0, 1.0, n_theta_X)
        cos_Y, w_Y = gauss_legendre_dvr(-1.0, 1.0, n_theta_Y)
        phi, w_phi = gauss_legendre_dvr(0.0, 2.0 * np.pi, n_phi)
        quad = AngularQuadrature(
            theta_X=np.arccos(cos_X),
            theta_weights_X=w_X,
            theta_Y=np.arccos(cos_Y),
            theta_weights_Y=w_Y,
            phi=phi,
            phi_weights=w_phi,
        )
    else:
        quad, _ = _build_quadrature(monomer_X, monomer_Y, n_theta_X=n_theta_X, n_theta_Y=n_theta_Y, n_phi=n_phi)

    a_labels = tuple(sorted({label for item in transforms for label in item.a_labels}))
    a_map = {label: i for i, label in enumerate(a_labels)}
    by_k: dict[int, set[int]] = {}
    for item in transforms:
        for state in item.bf:
            by_k.setdefault(state.two_K, set()).add(a_map[state.a])

    helicities = tuple(sorted(by_k))
    channels: list[SpinChannel] = []
    k_slices: dict[int, slice] = {}
    a_indices_by_K: dict[int, NDArray[np.intp]] = {}
    offset = 0
    for two_K in helicities:
        indices = np.asarray(sorted(by_k[two_K]), dtype=np.intp)
        a_indices_by_K[two_K] = indices
        k_slices[two_K] = slice(offset, offset + indices.size)
        offset += indices.size
        for a_idx in indices:
            a = a_labels[int(a_idx)]
            channels.append(
                SpinChannel(
                    block_X=a.beta_X.block,
                    tau_X=a.beta_X.tau,
                    block_Y=a.beta_Y.block,
                    tau_Y=a.beta_Y.tau,
                    two_fXY=a.two_fXY,
                    two_K=two_K,
                    E_int=0.0,
                )
            )

    minimal_basis = SpinChannelBasis(tuple(channels), monomer_X, monomer_Y, two_J=0, system_parity=1)
    spin_resolved = isinstance(resolved, SpinResolvedPES)
    vbasis = prepare_spin_vbasis(
        minimal_basis,
        quad,
        two_total_spins=resolved.two_total_spins if spin_resolved else None,
        orbital_states=resolved.orbital_states if spin_resolved else None,
        reflect_orbitals=not phi_full,
    )
    return ElectricBFVBasis(
        a_labels=a_labels,
        two_K=helicities,
        k_slices=k_slices,
        a_indices_by_K=a_indices_by_K,
        quadrature=quad,
        vbasis=vbasis,
    )


def resolve_electric_quadrature(
    potential_grid: PotentialGrid | None,
    monomer_X: SpinMonomerBasis,
    monomer_Y: SpinMonomerBasis,
    potential: PESWrapper | SpinResolvedPES,
    *,
    n_theta_X: int = 15,
    n_theta_Y: int = 15,
    n_phi: int = 12,
    molecule_exchange: int = 0,
) -> AngularQuadrature:
    """Validate an optional shared PotentialGrid (AB+CD_electric or SPIN_RESOLVED) and return quadrature."""
    if potential_grid is None:
        quad, raw_q = _build_quadrature(monomer_X, monomer_Y, n_theta_X=n_theta_X, n_theta_Y=n_theta_Y, n_phi=n_phi)
    else:
        if potential_grid.scattering_type not in (_SCATTERING_TYPE, ScatteringType.SPIN_RESOLVED):
            _require_type(potential_grid, _SCATTERING_TYPE)
        quad, raw_q = _quadrature_from_potential_grid(potential_grid, monomer_X, monomer_Y, potential, molecule_exchange=molecule_exchange)
    if molecule_exchange:
        validate_exchange_quadrature(
            monomer_X.vib.grids, monomer_Y.vib.grids, raw_q["cos_theta_X"], raw_q["cos_theta_Y"], raw_q["w_theta_X"], raw_q["w_theta_Y"]
        )
    return quad


def electric_vbasis_grid_metrics(bf_vbasis: ElectricBFVBasis) -> tuple[int, int]:
    """Return (potential_grid_size, interaction_itemsize) for window memory planning."""
    grid_size = prod(bf_vbasis.vbasis.grid_shape) if bf_vbasis.vbasis.grid_shape else 1
    if not bf_vbasis.vbasis.scalar:
        grid_size *= prod(bf_vbasis.vbasis.electronic_shape)
    interaction_itemsize = 8 if bf_vbasis.vbasis.scalar else 16
    return grid_size, interaction_itemsize


def contract_electric_bf_vk(
    bf_vbasis: ElectricBFVBasis,
    raw_potential: NDArray[np.float64] | NDArray[np.complex128],
) -> BFVKMatrices:
    """Contract one raw PES batch into compact per-two_K BF V^K blocks."""
    matrices = contract_spin_vbasis_by_K(bf_vbasis.vbasis, raw_potential, bf_vbasis.k_slices)
    basis = bf_vbasis.vbasis.basis
    return BFVKMatrices(
        bf_vbasis.a_labels,
        bf_vbasis.two_K,
        matrices,
        bf_vbasis.a_indices_by_K,
        monomer_X=basis.monomer_X,
        monomer_Y=basis.monomer_Y,
    )


def extract_bf_vk(
    transform: ElectricTransformBasis,
    potential: PESWrapper | LambdaPES | SpinResolvedPES,
    radial: Sequence[float] | NDArray[np.float64],
    *,
    n_theta_X: int = 15,
    n_theta_Y: int = 15,
    n_phi: int = 12,
    phi_full: bool = False,
    processes: int = 1,
) -> BFVKMatrices:
    """Prepare the BF V^K basis, evaluate the 5D PES grid once, and contract V^K blocks."""
    radial_values = np.asarray(radial, dtype=np.float64)
    if radial_values.ndim != 1 or radial_values.size == 0:
        raise ValueError("radial must be a nonempty one-dimensional array")
    resolved = as_spin_resolved_pes(potential, transform.monomer_X, transform.monomer_Y) if isinstance(potential, LambdaPES) else potential
    bf_vbasis = prepare_electric_bf_vbasis(
        transform,
        resolved,
        n_theta_X=n_theta_X,
        n_theta_Y=n_theta_Y,
        n_phi=n_phi,
        phi_full=phi_full,
    )
    raw = _evaluate_raw(
        transform.monomer_X,
        transform.monomer_Y,
        resolved,
        radial_values,
        bf_vbasis.quadrature,
        molecule_exchange=0,
        processes=processes,
    )
    return contract_electric_bf_vk(bf_vbasis, raw)


# ----------------------------------------------------------------------------------------
_SCATTERING_TYPE = ScatteringType.DIATOM_DIATOM_ELECTRIC


def _require_system(system: ScattSystem) -> FSElectricChannelBasis:
    if not isinstance(system.monomer_X, DiatomFSElectricBasis) or not isinstance(system.monomer_Y, DiatomFSElectricBasis):
        raise TypeError("AB+CD_electric requires two DiatomFSElectricBasis monomers")
    if not isinstance(system.potential, PESWrapper | LambdaPES | SpinResolvedPES):
        raise TypeError("AB+CD_electric requires a PESWrapper, LambdaPES, or SpinResolvedPES")
    if not isinstance(system.basis, FSElectricChannelBasis):
        raise TypeError("AB+CD_electric channels must be prepared by build_ScattSystem")
    if system.dd_ele_ele_coeff != 0.0:
        raise ValueError("AB+CD_electric does not yet support dd_ele_ele_coeff")
    basis = system.basis
    if basis.monomer_X is not system.monomer_X or basis.monomer_Y is not system.monomer_Y:
        raise ValueError("System and FSElectricChannelBasis must use the same field-dressed monomer objects")
    if system.two_M is None or basis.two_M != system.two_M:
        raise ValueError("System and FSElectricChannelBasis must have the same two_M")
    if basis.molecule_exchange != system.molecule_exchange or basis.reflection_symmetry != system.reflection_symmetry:
        raise ValueError("System and FSElectricChannelBasis must have the same molecule_exchange and reflection_symmetry")
    if basis.n_channel == 0 and not (basis.molecule_exchange or basis.reflection_symmetry):
        raise ValueError("AB+CD_electric requires at least one retained channel")
    return basis


def _resolve_potential(system: ScattSystem) -> PESWrapper | SpinResolvedPES:
    potential = system.potential
    monomer_X = cast(DiatomFSElectricBasis, system.monomer_X)
    monomer_Y = cast(DiatomFSElectricBasis, system.monomer_Y)
    if isinstance(potential, LambdaPES):
        return as_spin_resolved_pes(potential, monomer_X.monomer, monomer_Y.monomer)
    if isinstance(potential, PESWrapper | SpinResolvedPES):
        return potential
    raise TypeError("AB+CD_electric requires a PESWrapper, LambdaPES, or SpinResolvedPES")


def prepare_potential(
    system: ScattSystem,
    boundaries: Sequence[float],
    half_steps: Sequence[float],
    *,
    n_theta_X: int = 15,
    n_theta_Y: int = 15,
    n_phi: int = 12,
    processes: int = 1,
    storage: StoragePath = None,
    memory_mb: float = 512.0,
    compression: CompressionMode = "fast",
    overwrite: bool = False,
) -> PotentialGrid:
    """Evaluate and cache the raw five-dimensional PES grid for AB+CD_electric."""
    basis = _require_system(system)
    mon_X = cast(DiatomFSElectricBasis, system.monomer_X).monomer
    mon_Y = cast(DiatomFSElectricBasis, system.monomer_Y).monomer
    potential = _resolve_potential(system)
    quad, raw_q = _build_quadrature(mon_X, mon_Y, n_theta_X=n_theta_X, n_theta_Y=n_theta_Y, n_phi=n_phi)
    if basis.molecule_exchange:
        validate_exchange_quadrature(
            mon_X.vib.grids, mon_Y.vib.grids, raw_q["cos_theta_X"], raw_q["cos_theta_Y"], raw_q["w_theta_X"], raw_q["w_theta_Y"]
        )

    bounds, steps, sectors, radial = _potential_radial_grid(boundaries, half_steps)
    coords, weights = _grid_metadata(mon_X, mon_Y, potential, raw_q)

    return build_potential_grid(
        bounds,
        steps,
        sectors,
        radial,
        _SCATTERING_TYPE,
        coords,
        weights,
        lambda batch: _evaluate_raw(mon_X, mon_Y, potential, batch, quad, molecule_exchange=basis.molecule_exchange, processes=processes),
        storage=storage,
        memory_mb=memory_mb,
        compression=compression,
        overwrite=overwrite,
    )


def build_hamiltonian(
    system: ScattSystem,
    *,
    n_theta_X: int = 15,
    n_theta_Y: int = 15,
    n_phi: int = 12,
    potential_grid: PotentialGrid | None = None,
) -> ScattHamiltonian:
    """Build the fixed-M field-dressed SF Hamiltonian with V_d as the interaction."""
    channels = _require_system(system)
    if system.reduced_mass is None or not np.isfinite(system.reduced_mass) or system.reduced_mass <= 0.0:
        raise ValueError("AB+CD_electric requires a positive finite collision reduced mass")
    mon_X = cast(DiatomFSElectricBasis, system.monomer_X).monomer
    mon_Y = cast(DiatomFSElectricBasis, system.monomer_Y).monomer
    potential = _resolve_potential(system)

    quad = resolve_electric_quadrature(
        potential_grid,
        mon_X,
        mon_Y,
        potential,
        n_theta_X=n_theta_X,
        n_theta_Y=n_theta_Y,
        n_phi=n_phi,
        molecule_exchange=channels.molecule_exchange,
    )

    if channels.n_channel == 0:

        def empty_interaction(radial: float | NDArray[np.float64]) -> NDArray[np.float64]:
            r_arr = np.asarray(radial, dtype=np.float64)
            return np.empty((0, 0), dtype=np.float64) if r_arr.ndim == 0 else np.empty((r_arr.size, 0, 0), dtype=np.float64)

        return ScattHamiltonian(basis=channels, reduced_mass=system.reduced_mass, interaction=empty_interaction, approx=Approx.EXACT)

    transform = build_electric_transform(mon_X, mon_Y, channels)
    bf_vbasis = prepare_electric_bf_vbasis(transform, potential, quadrature=quad)
    grid_size, interaction_itemsize = electric_vbasis_grid_metrics(bf_vbasis)
    vbasis_handles: dict[tuple[str, int], SpinVBasisByKDevice] = {}
    transform_handles: dict[tuple[str, int], ElectricTransformDevice] = {}

    def raw_values(points: NDArray[np.float64]) -> NDArray[np.float64] | NDArray[np.complex128]:
        if potential_grid is not None:
            return cast(NDArray[np.float64] | NDArray[np.complex128], np.asarray(potential_grid.take(points)))
        return cast(
            NDArray[np.float64] | NDArray[np.complex128],
            np.asarray(_evaluate_raw(mon_X, mon_Y, potential, points, quad, molecule_exchange=channels.molecule_exchange)),
        )

    def interaction(radial: float | NDArray[np.float64]) -> NDArray[np.float64] | NDArray[np.complex128]:
        radial_array = np.asarray(radial, dtype=np.float64)
        scalar = radial_array.ndim == 0
        points = np.atleast_1d(radial_array)
        vk = contract_electric_bf_vk(bf_vbasis, raw_values(points))
        vd = assemble_dressed_potential(transform, vk)
        return vd[0] if scalar else vd

    def device_blocks(
        radial: NDArray[np.float64],
        selections: tuple[tuple[int, ...], ...],
        device: JaxDevice,
    ) -> tuple[jax.Array, ...]:
        key = (device.platform, device.id)
        if key not in vbasis_handles:
            vbasis_handles[key] = device_spin_vbasis_by_K(bf_vbasis.vbasis, bf_vbasis.k_slices, device)
            transform_handles[key] = device_electric_transform(transform, bf_vbasis.a_indices_by_K, device)
        values = (
            raw_values(radial)
            if potential_grid is None
            else cast(NDArray[np.float64] | NDArray[np.complex128] | jax.Array, potential_grid.take_device(radial, device))
        )
        vk_dev = contract_spin_vbasis_by_K_device(bf_vbasis.vbasis, vbasis_handles[key], values, device)
        del values
        vd_dev = assemble_dressed_potential_device(transform_handles[key], vk_dev, device)
        del vk_dev
        full_indices = tuple(range(channels.n_channel))
        if len(selections) == 1 and selections[0] == full_indices:
            return (vd_dev,)
        out: list[jax.Array] = []
        for indices in selections:
            idx_dev = jax.device_put(np.asarray(indices, dtype=np.int64), device)
            out.append(vd_dev[:, idx_dev[:, None], idx_dev[None, :]])
        return tuple(out)

    return ScattHamiltonian(
        basis=channels,
        reduced_mass=system.reduced_mass,
        interaction=interaction,
        approx=Approx.EXACT,
        device_block_interaction=device_blocks,
        potential_grid_size=grid_size,
        interaction_itemsize=interaction_itemsize,
    )


# ----------------------------------------------------------------------------------------
