"""Shared body-fixed potential projection and field-dressed propagation for static fields."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from math import prod
from numbers import Integral
from typing import cast

import jax
import numpy as np
from numpy.typing import NDArray

from pyticc._typing import JaxDevice
from pyticc.basis.angle import gauss_legendre_dvr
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
from pyticc.scattering.hamiltonian import HamiltonianArray, ScattHamiltonian
from pyticc.scattering.potential import (
    CompressionMode,
    PotentialGrid,
    StoragePath,
    _potential_radial_grid,
    build_potential_grid,
)
from pyticc.spin import electric_shared as shared
from pyticc.spin.channel import SpinChannel, SpinChannelBasis
from pyticc.spin.electric_channel import ElectricChannelBasis
from pyticc.spin.field_transform import (
    ALabel,
    BFVKMatrices,
    FieldTransformBasis,
    FieldTransformDevice,
    assemble_dressed_potential,
    assemble_dressed_potential_device,
    build_field_transform,
    device_field_transform,
)
from pyticc.spin.magnetic_channel import MagneticChannelBasis
from pyticc.spin.monomer import Monomer
from pyticc.system import Approx, ScatteringType, ScattSystem

from .field_terms import FieldInteractions


@dataclass(frozen=True)
class FieldBFVBasis:
    """Prepared J/M/P-independent BF V^K contraction basis for one or more transforms."""

    a_labels: tuple[ALabel, ...]
    two_K: tuple[int, ...]
    k_slices: dict[int, slice]
    a_indices_by_K: dict[int, NDArray[np.intp]]
    quadrature: AngularQuadrature
    vbasis: SpinVBasis


def _positive_integer(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer")
    result = int(value)
    if result < 1:
        raise ValueError(f"{name} must be positive")
    return result


def resolve_field_potential(
    potential: PESWrapper | LambdaPES | SpinResolvedPES,
    monomer_X: Monomer,
    monomer_Y: Monomer,
) -> PESWrapper | SpinResolvedPES:
    """Validate a scalar or matrix PES and promote a signed-Lambda PES."""
    if isinstance(potential, LambdaPES):
        resolved: PESWrapper | SpinResolvedPES = as_spin_resolved_pes(potential, monomer_X, monomer_Y)
    elif isinstance(potential, PESWrapper | SpinResolvedPES):
        resolved = potential
    else:
        raise TypeError("External-field scattering requires a PESWrapper, LambdaPES, or SpinResolvedPES")
    if isinstance(resolved, SpinResolvedPES):
        resolved.validate_monomers(monomer_X, monomer_Y)
    return resolved


def resolve_bf_quadrature(
    monomer_X: Monomer,
    monomer_Y: Monomer,
    *,
    n_theta: int = 24,
    n_theta_X: int = 15,
    n_theta_Y: int = 15,
    n_phi: int = 12,
    phi_full: bool = False,
) -> tuple[AngularQuadrature, dict[str, NDArray[np.float64]]]:
    """Build the geometry-specific BF quadrature and raw metadata arrays for X + Y."""
    both_diatom = monomer_X.is_diatom and monomer_Y.is_diatom
    if phi_full and not both_diatom:
        raise ValueError("phi_full is only valid for diatom-diatom five-dimensional grids")
    if monomer_X.is_atom and monomer_Y.is_diatom:
        n_theta = _positive_integer(n_theta, "n_theta")
        return _build_quadrature(monomer_X, monomer_Y, n_theta=n_theta)
    n_theta_X = _positive_integer(n_theta_X, "n_theta_X")
    n_theta_Y = _positive_integer(n_theta_Y, "n_theta_Y")
    n_phi = _positive_integer(n_phi, "n_phi")
    if both_diatom and phi_full:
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
        return quad, {
            "cos_theta_X": cos_X,
            "w_theta_X": w_X,
            "cos_theta_Y": cos_Y,
            "w_theta_Y": w_Y,
            "phi": phi,
            "w_phi": w_phi,
        }
    return _build_quadrature(monomer_X, monomer_Y, n_theta_X=n_theta_X, n_theta_Y=n_theta_Y, n_phi=n_phi)


def resolve_field_quadrature(
    potential_grid: PotentialGrid | None,
    monomer_X: Monomer,
    monomer_Y: Monomer,
    potential: PESWrapper | SpinResolvedPES,
    *,
    n_theta: int = 24,
    n_theta_X: int = 15,
    n_theta_Y: int = 15,
    n_phi: int = 12,
    molecule_exchange: int = 0,
    expected_type: ScatteringType | None = None,
) -> AngularQuadrature:
    """Validate a shared 2D or 5D PotentialGrid (electric, magnetic, or SPIN_RESOLVED) and return quadrature."""
    is_atom_diatom = monomer_X.is_atom and monomer_Y.is_diatom
    if potential_grid is None:
        quad, raw_q = resolve_bf_quadrature(
            monomer_X,
            monomer_Y,
            n_theta=n_theta,
            n_theta_X=n_theta_X,
            n_theta_Y=n_theta_Y,
            n_phi=n_phi,
        )
    else:
        if is_atom_diatom:
            allowed_types: tuple[ScatteringType, ...] = (
                ScatteringType.ATOM_DIATOM_ELECTRIC,
                ScatteringType.ATOM_DIATOM_MAGNETIC,
                ScatteringType.SPIN_RESOLVED,
            )
            label = (expected_type or ScatteringType.ATOM_DIATOM_ELECTRIC).value
        else:
            allowed_types = (
                ScatteringType.DIATOM_DIATOM_ELECTRIC,
                ScatteringType.DIATOM_DIATOM_MAGNETIC,
                ScatteringType.SPIN_RESOLVED,
            )
            label = (expected_type or ScatteringType.DIATOM_DIATOM_ELECTRIC).value
        if potential_grid.scattering_type not in allowed_types:
            raise TypeError(
                f"{label} requires a matching external-field or SPIN_RESOLVED PotentialGrid, but got {potential_grid.scattering_type.value}"
            )
        quad, raw_q = _quadrature_from_potential_grid(
            potential_grid,
            monomer_X,
            monomer_Y,
            potential,
            molecule_exchange=molecule_exchange,
        )
    if molecule_exchange and not is_atom_diatom:
        validate_exchange_quadrature(
            monomer_X.vib.grids,
            monomer_Y.vib.grids,
            raw_q["cos_theta_X"],
            raw_q["cos_theta_Y"],
            raw_q["w_theta_X"],
            raw_q["w_theta_Y"],
        )
    return quad


def prepare_field_bf_vbasis(
    transform: FieldTransformBasis | Sequence[FieldTransformBasis],
    potential: PESWrapper | LambdaPES | SpinResolvedPES,
    *,
    quadrature: AngularQuadrature | None = None,
    n_theta: int = 24,
    n_theta_X: int = 15,
    n_theta_Y: int = 15,
    n_phi: int = 12,
    phi_full: bool = False,
) -> FieldBFVBasis:
    r"""Prepare a minimal, J/M/P-independent SpinVBasis covering every needed (two_K, a)."""
    transforms = (transform,) if isinstance(transform, FieldTransformBasis) else tuple(transform)
    if not transforms:
        raise ValueError("At least one field transform is required")
    monomer_X, monomer_Y = transforms[0].monomer_X, transforms[0].monomer_Y
    if not isinstance(monomer_X, Monomer) or not isinstance(monomer_Y, Monomer):
        raise TypeError("BF V^K preparation requires two Monomer objects")
    for item in transforms[1:]:
        if item.monomer_X is not monomer_X or item.monomer_Y is not monomer_Y:
            raise ValueError("All field transforms must use the same field-free monomer objects")
    resolved = resolve_field_potential(potential, monomer_X, monomer_Y)

    both_diatom = monomer_X.is_diatom and monomer_Y.is_diatom
    if quadrature is None:
        quad, _ = resolve_bf_quadrature(
            monomer_X,
            monomer_Y,
            n_theta=n_theta,
            n_theta_X=n_theta_X,
            n_theta_Y=n_theta_Y,
            n_phi=n_phi,
            phi_full=phi_full,
        )
    else:
        if phi_full and not both_diatom:
            raise ValueError("phi_full is only valid for diatom-diatom five-dimensional grids")
        quad = quadrature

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
        reflect_orbitals=(not phi_full) if both_diatom else False,
    )
    return FieldBFVBasis(
        a_labels=a_labels,
        two_K=helicities,
        k_slices=k_slices,
        a_indices_by_K=a_indices_by_K,
        quadrature=quad,
        vbasis=vbasis,
    )


def field_vbasis_grid_metrics(
    bf_vbasis: FieldBFVBasis,
    *,
    is_real_pes: bool = False,
) -> tuple[int, int]:
    """Return (potential_grid_size, interaction_itemsize) for window memory planning."""
    vbasis = bf_vbasis.vbasis
    grid_size = prod(vbasis.grid_shape) if vbasis.grid_shape else 1
    if not vbasis.scalar:
        grid_size *= prod(vbasis.electronic_shape)
    if vbasis.scalar:
        interaction_itemsize = 8
    elif is_real_pes and vbasis.projectors is not None:
        is_real_amps = not any(np.iscomplexobj(a) for ch in vbasis.amplitudes for a in ch.values())
        is_real_proj = bool(np.all(vbasis.projectors.imag == 0.0))
        interaction_itemsize = 8 if (is_real_amps and is_real_proj) else 16
    else:
        interaction_itemsize = 16
    return grid_size, interaction_itemsize


def contract_field_bf_vk(
    bf_vbasis: FieldBFVBasis,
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


def extract_field_bf_vk(
    transform: FieldTransformBasis,
    potential: PESWrapper | LambdaPES | SpinResolvedPES,
    radial: Sequence[float] | NDArray[np.float64],
    *,
    quadrature: AngularQuadrature | None = None,
    n_theta: int = 24,
    n_theta_X: int = 15,
    n_theta_Y: int = 15,
    n_phi: int = 12,
    phi_full: bool = False,
    processes: int = 1,
) -> BFVKMatrices:
    """Prepare the BF V^K basis, evaluate the raw PES grid once, and contract V^K blocks."""
    radial_values = np.asarray(radial, dtype=np.float64)
    if radial_values.ndim != 1 or radial_values.size == 0:
        raise ValueError("radial must be a nonempty one-dimensional array")
    resolved = resolve_field_potential(potential, transform.monomer_X, transform.monomer_Y)
    bf_vbasis = prepare_field_bf_vbasis(
        transform,
        resolved,
        quadrature=quadrature,
        n_theta=n_theta,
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
    return contract_field_bf_vk(bf_vbasis, raw)


def _build_field_hamiltonian(
    system: ScattSystem,
    channels: ElectricChannelBasis | MagneticChannelBasis,
    potential: PESWrapper | SpinResolvedPES,
    quadrature: AngularQuadrature,
    *,
    evaluate_raw: Callable[[NDArray[np.float64]], HamiltonianArray],
    potential_grid: PotentialGrid | None = None,
) -> ScattHamiltonian:
    """Build a fixed-M field-dressed SF Hamiltonian from shared BF V^K assembly."""
    if system.reduced_mass is None or not np.isfinite(system.reduced_mass) or system.reduced_mass <= 0.0:
        raise ValueError("External-field Hamiltonian requires a positive finite collision reduced mass")
    if channels.n_channel == 0:

        def empty_interaction(radial: float | NDArray[np.float64]) -> NDArray[np.float64]:
            r_arr = np.asarray(radial, dtype=np.float64)
            return np.empty((0, 0), dtype=np.float64) if r_arr.ndim == 0 else np.empty((r_arr.size, 0, 0), dtype=np.float64)

        return ScattHamiltonian(basis=channels, reduced_mass=system.reduced_mass, interaction=empty_interaction, approx=Approx.EXACT)

    transform = build_field_transform(channels.monomer_X.monomer, channels.monomer_Y.monomer, channels)
    bf_vbasis = prepare_field_bf_vbasis(transform, potential, quadrature=quadrature)
    plan = shared.build_shared_coupled_plan([transform], bf_vbasis.a_labels) if system.interaction_terms else None
    interactions = FieldInteractions(plan, quadrature, system.interaction_terms) if plan else None
    shared_handles = {}
    is_real_pes = isinstance(system.potential, PESWrapper | LambdaPES) or (
        potential_grid is not None and not np.issubdtype(potential_grid.values.dtype, np.complexfloating)
    )
    grid_size, interaction_itemsize = field_vbasis_grid_metrics(bf_vbasis, is_real_pes=is_real_pes)
    vbasis_handles: dict[tuple[str, int], SpinVBasisByKDevice] = {}
    transform_handles: dict[tuple[str, int], FieldTransformDevice] = {}

    def raw_values(points: NDArray[np.float64]) -> NDArray[np.float64] | NDArray[np.complex128]:
        if potential_grid is not None:
            return cast(NDArray[np.float64] | NDArray[np.complex128], np.asarray(potential_grid.take(points)))
        return cast(NDArray[np.float64] | NDArray[np.complex128], np.asarray(evaluate_raw(points)))

    def interaction(radial: float | NDArray[np.float64]) -> NDArray[np.float64] | NDArray[np.complex128]:
        radial_array = np.asarray(radial, dtype=np.float64)
        scalar = radial_array.ndim == 0
        points = np.atleast_1d(radial_array)
        vk = contract_field_bf_vk(bf_vbasis, raw_values(points))
        if interactions is None:
            vd = assemble_dressed_potential(transform, vk)
        else:
            vc = shared.assemble_shared_coupled_blocks(plan, vk)
            vd = shared.assemble_dressed_from_coupled(plan.fields[0], interactions.add(vc, points))
        return vd[0] if scalar else vd

    def device_blocks(
        radial: NDArray[np.float64],
        selections: tuple[tuple[int, ...], ...],
        device: JaxDevice,
    ) -> tuple[jax.Array, ...]:
        key = (device.platform, device.id)
        if key not in vbasis_handles:
            vbasis_handles[key] = device_spin_vbasis_by_K(bf_vbasis.vbasis, bf_vbasis.k_slices, device)
            if plan is None:
                transform_handles[key] = device_field_transform(transform, bf_vbasis.a_indices_by_K, device)
            else:
                shared_handles[key] = shared.device_shared_coupled_plan(plan, bf_vbasis.a_indices_by_K, device)
        values = (
            raw_values(radial)
            if potential_grid is None
            else cast(NDArray[np.float64] | NDArray[np.complex128] | jax.Array, potential_grid.take_device(radial, device))
        )
        vk_dev = contract_spin_vbasis_by_K_device(bf_vbasis.vbasis, vbasis_handles[key], values, device)
        del values
        if interactions is None:
            vd_dev = assemble_dressed_potential_device(transform_handles[key], vk_dev, device)
        else:
            handle = shared_handles[key]
            vc = shared.assemble_shared_coupled_blocks_device(handle, vk_dev)
            vd_dev = shared.assemble_dressed_from_coupled_device(handle.fields[0], interactions.add(vc, radial, device), device)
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


def _validate_field_cached_grid(
    basis: ElectricChannelBasis | MagneticChannelBasis,
    mon_X: Monomer,
    mon_Y: Monomer,
    potential: PESWrapper | SpinResolvedPES,
    scattering_type: ScatteringType,
    grid: PotentialGrid,
    **orders: int,
) -> None:
    _, raw = resolve_bf_quadrature(mon_X, mon_Y, **orders)
    coordinates, weights = _grid_metadata(mon_X, mon_Y, potential, raw)
    resolve_field_quadrature(
        grid,
        mon_X,
        mon_Y,
        potential,
        molecule_exchange=basis.molecule_exchange,
        expected_type=scattering_type,
    )
    for name, values in coordinates:
        grid.require_axis(name, values)
    for name, values in weights:
        grid.require_axis(name, values, weight=True)


def _prepare_field_potential(
    basis: ElectricChannelBasis | MagneticChannelBasis,
    mon_X: Monomer,
    mon_Y: Monomer,
    potential: PESWrapper | SpinResolvedPES,
    scattering_type: ScatteringType,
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
    quad, raw_q = resolve_bf_quadrature(
        mon_X,
        mon_Y,
        n_theta=n_theta,
        n_theta_X=n_theta_X,
        n_theta_Y=n_theta_Y,
        n_phi=n_phi,
    )
    if basis.molecule_exchange:
        validate_exchange_quadrature(
            mon_X.vib.grids,
            mon_Y.vib.grids,
            raw_q["cos_theta_X"],
            raw_q["cos_theta_Y"],
            raw_q["w_theta_X"],
            raw_q["w_theta_Y"],
        )
    bounds, steps, sectors, radial = _potential_radial_grid(boundaries, half_steps)
    coords, weights = _grid_metadata(mon_X, mon_Y, potential, raw_q)
    return build_potential_grid(
        bounds,
        steps,
        sectors,
        radial,
        scattering_type,
        coords,
        weights,
        lambda batch: _evaluate_raw(mon_X, mon_Y, potential, batch, quad, molecule_exchange=basis.molecule_exchange, processes=processes),
        storage=storage,
        memory_mb=memory_mb,
        compression=compression,
        overwrite=overwrite,
    )
